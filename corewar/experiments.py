"""Experiment sweep runner for Core War evolution."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from corewar.assembler import disassemble
from corewar.benchmarks import get_benchmarks
from corewar.evolution import (
    EvolutionConfig,
    EvolutionState,
    Genome,
    evaluate_against_opponents,
    run_evolution,
)
from corewar.isa import OPCODE_NAMES
from corewar.novelty import NoveltyTracker, compute_behavior_signatures

logger = logging.getLogger(__name__)

ENVIRONMENT_TO_MODE: dict[str, str] = {
    "static": "fixed",
    "changing": "rotating",
    "coevolution": "coevolution",
}


@dataclass
class SweepConfig:
    output_dir: str = "results"
    core_sizes: list[int] = field(default_factory=lambda: [800, 8000])
    mutation_rates: list[float] = field(default_factory=lambda: [0.03, 0.10, 0.25])
    environments: list[str] = field(default_factory=lambda: ["static", "changing"])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])

    pop_size: int = 120
    generations: int = 60
    max_len: int = 50
    init_min_len: int = 4
    init_max_len: int = 20
    max_cycles: int = 16000
    max_processes: int = 1000
    opponents_per_eval: int = 5
    survival_weight: float = 0.25
    crossover_rate: float = 0.7
    tournament_size: int = 4
    elitism: int = 4
    rotation_period: int = 15
    rotation_subset_size: int = 2
    diversity_sample_size: int = 30
    operand_perturb_std: float = 10.0
    min_battle_gap: int = 10
    probe_cycles: int = 500
    bench_eval_top_k: int = 5
    bench_eval_repeats: int = 2

    @classmethod
    def from_file(cls, path: str | Path) -> SweepConfig:
        config_path = Path(path)
        text = config_path.read_text(encoding="utf-8")
        if config_path.suffix.lower() in (".yaml", ".yml"):
            parsed_config = yaml.safe_load(text) or {}
        elif config_path.suffix.lower() == ".json":
            parsed_config = json.loads(text)
        else:
            raise ValueError(f"Unsupported config extension: {config_path.suffix!r}")
        return cls(**parsed_config)


def evaluate_subset_vs_benchmarks(
    candidates: Sequence[Genome],
    benchmarks: Sequence[Genome],
    core_size: int,
    max_cycles: int,
    max_processes: int,
    survival_weight: float,
    min_gap: int,
    repeats: int,
    rng: np.random.Generator,
) -> np.ndarray:
    num_c = len(candidates)
    num_b = len(benchmarks)
    pair_a = np.repeat(np.arange(num_c, dtype=np.int32), num_b * repeats)
    pair_b = np.tile(np.repeat(np.arange(num_b, dtype=np.int32), repeats), num_c)
    return evaluate_against_opponents(
        population=candidates,
        opponents=benchmarks,
        pair_a=pair_a,
        pair_b=pair_b,
        core_size=core_size,
        max_cycles=max_cycles,
        max_processes=max_processes,
        survival_weight=survival_weight,
        min_gap=min_gap,
        rng=rng,
    )


def _csv_fieldnames() -> list[str]:
    base = [
        "condition_id",
        "core_size",
        "mutation_rate",
        "environment",
        "seed",
        "generation",
        "mean_fitness",
        "best_fitness",
        "best_bench_fitness",
        "top5_bench_fitness",
        "mean_length",
        "diversity",
        "novelty",
        "unique_behaviors",
        "cumulative_behaviors",
    ]
    opcode_cols = [f"frac_{name}" for name in OPCODE_NAMES.values()]
    return base + opcode_cols


def run_single_condition(
    sweep: SweepConfig,
    core_size: int,
    mutation_rate: float,
    environment: str,
    seed: int,
    benchmarks_dict: dict[str, Genome],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if environment not in ENVIRONMENT_TO_MODE:
        raise ValueError(
            f"Unknown environment {environment!r}. Expected one of {list(ENVIRONMENT_TO_MODE)}."
        )
    opp_mode = ENVIRONMENT_TO_MODE[environment]
    condition_id = f"N{core_size}_mut{mutation_rate:.3g}_{environment}"

    evo_cfg = EvolutionConfig(
        pop_size=sweep.pop_size,
        generations=sweep.generations,
        max_len=sweep.max_len,
        init_min_len=sweep.init_min_len,
        init_max_len=sweep.init_max_len,
        core_size=core_size,
        max_cycles=sweep.max_cycles,
        max_processes=min(sweep.max_processes, core_size),
        opponents_per_eval=sweep.opponents_per_eval,
        survival_weight=sweep.survival_weight,
        mutation_rate=mutation_rate,
        crossover_rate=sweep.crossover_rate,
        tournament_size=sweep.tournament_size,
        elitism=sweep.elitism,
        opponent_mode=opp_mode,
        benchmark_names=list(benchmarks_dict.keys()),
        rotation_period=sweep.rotation_period,
        rotation_subset_size=sweep.rotation_subset_size,
        diversity_sample_size=sweep.diversity_sample_size,
        operand_perturb_std=sweep.operand_perturb_std,
        min_battle_gap=sweep.min_battle_gap,
        seed=seed,
    )

    benchmarks_list = list(benchmarks_dict.values())
    tracker = NoveltyTracker()
    eval_rng = np.random.default_rng(seed + 100_003)
    rows: list[dict[str, Any]] = []

    best_overall_bench_score = -1.0
    best_overall_genome: Genome = []

    def on_generation(state: EvolutionState, fitness: np.ndarray) -> None:
        nonlocal best_overall_bench_score, best_overall_genome
        stats = state.history[-1]

        sigs = compute_behavior_signatures(
            state.population,
            core_size=core_size,
            max_processes=min(sweep.max_processes, core_size),
            probe_cycles=sweep.probe_cycles,
        )
        novelty_frac, unique_beh, cum_beh = tracker.update(sigs)

        top_k = min(sweep.bench_eval_top_k, len(state.population))
        top_indices = np.argsort(-fitness, kind="mergesort")[:top_k]
        top_candidates = [state.population[int(i)] for i in top_indices]

        if opp_mode == "fixed":
            bench_scores = fitness[top_indices]
        else:
            bench_scores = evaluate_subset_vs_benchmarks(
                candidates=top_candidates,
                benchmarks=benchmarks_list,
                core_size=core_size,
                max_cycles=sweep.max_cycles,
                max_processes=min(sweep.max_processes, core_size),
                survival_weight=sweep.survival_weight,
                min_gap=sweep.min_battle_gap,
                repeats=sweep.bench_eval_repeats,
                rng=eval_rng,
            )

        best_bench = float(np.max(bench_scores))
        mean_top5_bench = float(np.mean(bench_scores))
        if best_bench > best_overall_bench_score:
            best_overall_bench_score = best_bench
            best_overall_genome = list(top_candidates[int(np.argmax(bench_scores))])

        total_ops = max(1, sum(stats.opcode_counts.values()))
        row: dict[str, Any] = {
            "condition_id": condition_id,
            "core_size": core_size,
            "mutation_rate": mutation_rate,
            "environment": environment,
            "seed": seed,
            "generation": stats.generation,
            "mean_fitness": round(stats.mean_fitness, 6),
            "best_fitness": round(stats.best_fitness, 6),
            "best_bench_fitness": round(best_bench, 6),
            "top5_bench_fitness": round(mean_top5_bench, 6),
            "mean_length": round(stats.mean_length, 4),
            "diversity": round(stats.diversity, 6),
            "novelty": round(novelty_frac, 6),
            "unique_behaviors": unique_beh,
            "cumulative_behaviors": cum_beh,
        }
        for name in OPCODE_NAMES.values():
            row[f"frac_{name}"] = round(stats.opcode_counts.get(name, 0) / total_ops, 6)
        rows.append(row)

    final_state = run_evolution(evo_cfg, on_generation=on_generation)

    # Evaluate elites (placed at indices 0..elitism-1) and leading slice of final offspring.
    final_eval_count = min(40, len(final_state.population))
    final_scores = evaluate_subset_vs_benchmarks(
        candidates=final_state.population[:final_eval_count],
        benchmarks=benchmarks_list,
        core_size=core_size,
        max_cycles=sweep.max_cycles,
        max_processes=min(sweep.max_processes, core_size),
        survival_weight=sweep.survival_weight,
        min_gap=sweep.min_battle_gap,
        repeats=sweep.bench_eval_repeats,
        rng=eval_rng,
    )
    best_final_idx = int(np.argmax(final_scores))
    best_final_score = float(final_scores[best_final_idx])
    if best_final_score > best_overall_bench_score:
        best_overall_bench_score = best_final_score
        best_overall_genome = list(final_state.population[best_final_idx])

    genome_record = {
        "condition_id": condition_id,
        "core_size": core_size,
        "mutation_rate": mutation_rate,
        "environment": environment,
        "seed": seed,
        "best_bench_fitness": round(best_overall_bench_score, 6),
        "best_genome": [list(inst.to_tuple()) for inst in best_overall_genome],
        "assembly": disassemble(best_overall_genome, core_size=core_size),
    }
    return rows, genome_record


def _run_task(
    task: tuple[SweepConfig, int, float, str, int, dict[str, Genome]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sweep, core_size, mut_rate, env, seed, benchmarks_dict = task
    return run_single_condition(
        sweep=sweep,
        core_size=core_size,
        mutation_rate=mut_rate,
        environment=env,
        seed=seed,
        benchmarks_dict=benchmarks_dict,
    )


def run_sweep(
    sweep: SweepConfig,
    verbose: bool = True,
    workers: int = 1,
) -> tuple[Path, Path]:
    out_dir = Path(sweep.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "sweep_metrics.csv"
    genomes_path = out_dir / "best_genomes.json"
    config_snapshot_path = out_dir / "sweep_config_used.json"

    config_snapshot_path.write_text(json.dumps(asdict(sweep), indent=2), encoding="utf-8")
    benchmarks_dict = get_benchmarks()

    tasks: list[tuple[SweepConfig, int, float, str, int, dict[str, Genome]]] = []
    for core_size in sweep.core_sizes:
        for mut_rate in sweep.mutation_rates:
            for env in sweep.environments:
                for seed in sweep.seeds:
                    tasks.append((sweep, core_size, mut_rate, env, seed, benchmarks_dict))

    total_runs = len(tasks)
    results: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    if workers <= 1:
        for run_idx, task in enumerate(tasks, start=1):
            _, core_size, mut_rate, env, seed, _ = task
            if verbose:
                logger.info(
                    "[%d/%d] core=%s mut=%s env=%s seed=%s",
                    run_idx,
                    total_runs,
                    core_size,
                    mut_rate,
                    env,
                    seed,
                )
            results.append(_run_task(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for run_idx, run_output in enumerate(pool.map(_run_task, tasks), start=1):
                _, core_size, mut_rate, env, seed, _ = tasks[run_idx - 1]
                if verbose:
                    logger.info(
                        "[%d/%d] core=%s mut=%s env=%s seed=%s",
                        run_idx,
                        total_runs,
                        core_size,
                        mut_rate,
                        env,
                        seed,
                    )
                results.append(run_output)

    fieldnames = _csv_fieldnames()
    all_genome_records: list[dict[str, Any]] = []
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rows, genome_rec in results:
            writer.writerows(rows)
            all_genome_records.append(genome_rec)

    genomes_path.write_text(json.dumps(all_genome_records, indent=2), encoding="utf-8")
    return csv_path, genomes_path
