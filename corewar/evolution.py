"""Evolutionary algorithm for Core War programs."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from corewar.battle import evaluate_pair_batch_kernel, pack_programs
from corewar.benchmarks import get_benchmarks
from corewar.isa import OPCODE_NAMES, Instruction, Mode, Opcode

Genome = list[Instruction]

_ALL_OPCODES = tuple(Opcode)
_ALL_MODES = tuple(Mode)


@dataclass
class EvolutionConfig:
    pop_size: int = 200
    generations: int = 100
    max_len: int = 50
    init_min_len: int = 4
    init_max_len: int = 20
    core_size: int = 8000
    max_cycles: int = 80_000
    max_processes: int = 8000
    opponents_per_eval: int = 5
    survival_weight: float = 0.25
    mutation_rate: float = 0.1
    crossover_rate: float = 0.7
    tournament_size: int = 4
    elitism: int = 4
    opponent_mode: str = "coevolution"  # "coevolution", "fixed", or "rotating"
    benchmark_names: list[str] | None = None
    rotation_period: int = 20
    rotation_subset_size: int = 2
    diversity_sample_size: int = 30
    operand_perturb_std: float = 10.0
    min_battle_gap: int = 10
    checkpoint_every: int = 0
    checkpoint_dir: str | None = None
    seed: int = 42


@dataclass
class GenerationStats:
    generation: int
    mean_fitness: float
    best_fitness: float
    mean_length: float
    diversity: float
    opcode_counts: dict[str, int]


@dataclass
class EvolutionState:
    config: EvolutionConfig
    generation: int
    population: list[Genome]
    rng: np.random.Generator
    history: list[GenerationStats] = field(default_factory=list)
    best_genome: Genome = field(default_factory=list)
    best_fitness: float = -1.0


def random_instruction(rng: np.random.Generator, core_size: int) -> Instruction:
    opcode = _ALL_OPCODES[int(rng.integers(0, len(_ALL_OPCODES)))]
    mode_a = _ALL_MODES[int(rng.integers(0, len(_ALL_MODES)))]
    mode_b = _ALL_MODES[int(rng.integers(0, len(_ALL_MODES)))]
    op_a = int(rng.integers(-core_size // 2, core_size // 2 + 1))
    op_b = int(rng.integers(-core_size // 2, core_size // 2 + 1))
    return Instruction(opcode=opcode, mode_a=mode_a, op_a=op_a, mode_b=mode_b, op_b=op_b)


def random_genome(
    rng: np.random.Generator,
    min_len: int,
    max_len: int,
    core_size: int,
) -> Genome:
    length = int(rng.integers(min_len, max_len + 1))
    return [random_instruction(rng, core_size) for _ in range(length)]


def mutate_opcode(inst: Instruction, rng: np.random.Generator) -> Instruction:
    choices = [op for op in _ALL_OPCODES if op != inst.opcode]
    new_op = choices[int(rng.integers(0, len(choices)))]
    return Instruction(new_op, inst.mode_a, inst.op_a, inst.mode_b, inst.op_b)


def mutate_mode(inst: Instruction, rng: np.random.Generator) -> Instruction:
    if rng.random() < 0.5:
        choices = [m for m in _ALL_MODES if m != inst.mode_a]
        new_ma = choices[int(rng.integers(0, len(choices)))]
        return Instruction(inst.opcode, new_ma, inst.op_a, inst.mode_b, inst.op_b)
    choices = [m for m in _ALL_MODES if m != inst.mode_b]
    new_mb = choices[int(rng.integers(0, len(choices)))]
    return Instruction(inst.opcode, inst.mode_a, inst.op_a, new_mb, inst.op_b)


def mutate_operand(
    inst: Instruction,
    rng: np.random.Generator,
    core_size: int,
    perturb_std: float = 10.0,
) -> Instruction:
    mutate_a = rng.random() < 0.5
    if rng.random() < 0.1:
        new_val = int(rng.integers(-core_size // 2, core_size // 2 + 1))
    else:
        delta = int(np.round(rng.normal(0.0, perturb_std)))
        if delta == 0:
            delta = 1 if rng.random() < 0.5 else -1
        base = inst.op_a if mutate_a else inst.op_b
        new_val = base + delta

    if mutate_a:
        return Instruction(inst.opcode, inst.mode_a, new_val, inst.mode_b, inst.op_b)
    return Instruction(inst.opcode, inst.mode_a, inst.op_a, inst.mode_b, new_val)


def mutate_insert(
    genome: Genome,
    rng: np.random.Generator,
    max_len: int,
    core_size: int,
) -> Genome:
    out = list(genome)
    if len(out) < max_len:
        pos = int(rng.integers(0, len(out) + 1))
        out.insert(pos, random_instruction(rng, core_size))
    return out


def mutate_delete(genome: Genome, rng: np.random.Generator) -> Genome:
    out = list(genome)
    if len(out) > 1:
        pos = int(rng.integers(0, len(out)))
        del out[pos]
    return out


def mutate_genome(
    genome: Genome,
    rng: np.random.Generator,
    mutation_rate: float,
    max_len: int,
    core_size: int,
    perturb_std: float = 10.0,
) -> Genome:
    """Mutate each instruction at ``mutation_rate`` plus one insert/delete check per genome."""
    mutated: Genome = []
    for inst in genome:
        candidate = inst
        if rng.random() < mutation_rate:
            op_choice = int(rng.integers(0, 3))
            if op_choice == 0:
                candidate = mutate_opcode(candidate, rng)
            elif op_choice == 1:
                candidate = mutate_mode(candidate, rng)
            else:
                candidate = mutate_operand(
                    candidate, rng, core_size=core_size, perturb_std=perturb_std
                )
        mutated.append(candidate)

    if rng.random() < mutation_rate:
        mutated = mutate_insert(mutated, rng, max_len=max_len, core_size=core_size)
    if rng.random() < mutation_rate:
        mutated = mutate_delete(mutated, rng)

    return mutated


def one_point_crossover(
    parent_a: Genome,
    parent_b: Genome,
    rng: np.random.Generator,
    max_len: int,
) -> tuple[Genome, Genome]:
    cut_a = int(rng.integers(0, len(parent_a) + 1))
    cut_b = int(rng.integers(0, len(parent_b) + 1))

    child1 = list(parent_a[:cut_a]) + list(parent_b[cut_b:])
    child2 = list(parent_b[:cut_b]) + list(parent_a[cut_a:])

    if not child1:
        child1 = [parent_a[0]]
    if not child2:
        child2 = [parent_b[0]]

    return child1[:max_len], child2[:max_len]


def normalized_edit_distance(a: Genome, b: Genome, core_size: int | None = None) -> float:
    """Levenshtein distance normalized by max length; wraps operands if core_size is given."""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 0.0
    seq_a = [inst.to_tuple(core_size) for inst in a]
    seq_b = [inst.to_tuple(core_size) for inst in b]

    prev = list(range(lb + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[lb] / max(la, lb)


def population_diversity(
    population: Sequence[Genome],
    rng: np.random.Generator,
    sample_size: int = 30,
    core_size: int | None = None,
) -> float:
    n = len(population)
    if n < 2:
        return 0.0
    k = min(sample_size, n)
    indices = rng.choice(n, size=k, replace=False)
    total = 0.0
    pairs = 0
    for i in range(k):
        gi = population[int(indices[i])]
        for j in range(i + 1, k):
            total += normalized_edit_distance(gi, population[int(indices[j])], core_size=core_size)
            pairs += 1
    return total / pairs if pairs > 0 else 0.0


def opcode_distribution(population: Sequence[Genome]) -> dict[str, int]:
    counts = {name: 0 for name in OPCODE_NAMES.values()}
    for genome in population:
        for inst in genome:
            counts[OPCODE_NAMES[Opcode(inst.opcode)]] += 1
    return counts


def _sample_non_overlapping_starts(
    lengths_a: np.ndarray,
    lengths_b: np.ndarray,
    core_size: int,
    min_gap: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    m = lengths_a.shape[0]
    max_free = core_size - lengths_a - lengths_b - min_gap
    if np.any(max_free < min_gap):
        raise ValueError(f"core_size={core_size} too small for programs with min_gap={min_gap}.")
    gaps = rng.integers(min_gap, max_free + 1)
    start_a = rng.integers(0, core_size, size=(m,), dtype=np.int32)
    start_b = (start_a + lengths_a + gaps) % core_size
    return start_a, start_b.astype(np.int32)


def evaluate_against_opponents(
    population: Sequence[Genome],
    opponents: Sequence[Genome],
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    core_size: int,
    max_cycles: int,
    max_processes: int,
    survival_weight: float,
    min_gap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    instrs_a, offsets_a, lengths_a = pack_programs(population, core_size=core_size)
    if opponents is population:
        instrs_b, offsets_b, lengths_b = instrs_a, offsets_a, lengths_a
    else:
        instrs_b, offsets_b, lengths_b = pack_programs(opponents, core_size=core_size)

    start_a, start_b = _sample_non_overlapping_starts(
        lengths_a[pair_a],
        lengths_b[pair_b],
        core_size=core_size,
        min_gap=min_gap,
        rng=rng,
    )

    winners, _, survival = evaluate_pair_batch_kernel(
        instrs_a,
        offsets_a,
        lengths_a,
        instrs_b,
        offsets_b,
        lengths_b,
        pair_a.astype(np.int32),
        pair_b.astype(np.int32),
        start_a,
        start_b,
        int(core_size),
        int(max_processes),
        int(max_cycles),
    )

    win_pts = np.where(winners == 0, 1.0, np.where(winners == -1, 0.5, 0.0))
    surv_pts = survival_weight * (survival[:, 0].astype(np.float64) / float(max_cycles))
    battle_scores = win_pts + surv_pts

    pop_len = len(population)
    totals = np.bincount(pair_a, weights=battle_scores, minlength=pop_len)
    counts = np.bincount(pair_a, minlength=pop_len)
    return totals / np.maximum(counts, 1)


def _select_rotating_opponents(
    benchmarks: Sequence[Genome],
    generation: int,
    rotation_period: int,
    subset_size: int,
) -> list[Genome]:
    num_bench = len(benchmarks)
    step = (generation // max(1, rotation_period)) * max(1, subset_size)
    return [benchmarks[(step + i) % num_bench] for i in range(min(subset_size, num_bench))]


def evaluate_population(
    population: Sequence[Genome],
    config: EvolutionConfig,
    generation: int,
    rng: np.random.Generator,
    benchmarks: Sequence[Genome] | None = None,
) -> np.ndarray:
    pop_size = len(population)
    k = config.opponents_per_eval

    if config.opponent_mode == "coevolution":
        if pop_size < 2:
            raise ValueError("Coevolution requires pop_size >= 2.")
        pair_a = np.repeat(np.arange(pop_size, dtype=np.int32), k)
        # Offset indices >= pair_a so an individual never fights itself.
        raw_opp = rng.integers(0, pop_size - 1, size=pop_size * k, dtype=np.int32)
        pair_b = np.where(raw_opp >= pair_a, raw_opp + 1, raw_opp)
        opponents: Sequence[Genome] = population
    else:
        bench_list = (
            list(benchmarks)
            if benchmarks is not None
            else list(get_benchmarks(config.benchmark_names).values())
        )
        if config.opponent_mode == "fixed":
            opponents = bench_list
        elif config.opponent_mode == "rotating":
            opponents = _select_rotating_opponents(
                bench_list,
                generation=generation,
                rotation_period=config.rotation_period,
                subset_size=config.rotation_subset_size,
            )
        else:
            raise ValueError(f"Unsupported opponent_mode: {config.opponent_mode!r}")

        num_opp = len(opponents)
        pair_a = np.repeat(np.arange(pop_size, dtype=np.int32), num_opp)
        pair_b = np.tile(np.arange(num_opp, dtype=np.int32), pop_size)

    return evaluate_against_opponents(
        population=population,
        opponents=opponents,
        pair_a=pair_a,
        pair_b=pair_b,
        core_size=config.core_size,
        max_cycles=config.max_cycles,
        max_processes=config.max_processes,
        survival_weight=config.survival_weight,
        min_gap=config.min_battle_gap,
        rng=rng,
    )


def tournament_select(
    population: Sequence[Genome],
    fitness: np.ndarray,
    tournament_size: int,
    rng: np.random.Generator,
) -> Genome:
    idx = rng.integers(0, len(population), size=tournament_size)
    best_idx = int(idx[int(np.argmax(fitness[idx]))])
    return list(population[best_idx])


def make_next_generation(
    population: Sequence[Genome],
    fitness: np.ndarray,
    config: EvolutionConfig,
    rng: np.random.Generator,
) -> list[Genome]:
    pop_size = len(population)
    order = np.argsort(-fitness, kind="mergesort")
    next_pop: list[Genome] = [list(population[int(i)]) for i in order[: config.elitism]]

    while len(next_pop) < pop_size:
        parent_a = tournament_select(population, fitness, config.tournament_size, rng)
        parent_b = tournament_select(population, fitness, config.tournament_size, rng)
        if rng.random() < config.crossover_rate:
            child_a, child_b = one_point_crossover(parent_a, parent_b, rng, max_len=config.max_len)
        else:
            child_a, child_b = parent_a, parent_b

        next_pop.append(
            mutate_genome(
                child_a,
                rng,
                mutation_rate=config.mutation_rate,
                max_len=config.max_len,
                core_size=config.core_size,
                perturb_std=config.operand_perturb_std,
            )
        )
        if len(next_pop) < pop_size:
            next_pop.append(
                mutate_genome(
                    child_b,
                    rng,
                    mutation_rate=config.mutation_rate,
                    max_len=config.max_len,
                    core_size=config.core_size,
                    perturb_std=config.operand_perturb_std,
                )
            )
    return next_pop


def init_evolution(config: EvolutionConfig) -> EvolutionState:
    rng = np.random.default_rng(config.seed)
    population = [
        random_genome(
            rng,
            min_len=config.init_min_len,
            max_len=min(config.init_max_len, config.max_len),
            core_size=config.core_size,
        )
        for _ in range(config.pop_size)
    ]
    return EvolutionState(
        config=config,
        generation=0,
        population=population,
        rng=rng,
    )


def save_checkpoint(path: str | Path, state: EvolutionState) -> None:
    """Save evolution state, including RNG bit-generator state for exact resume."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "config": asdict(state.config),
        "generation": state.generation,
        "population": [[list(inst.to_tuple()) for inst in g] for g in state.population],
        "rng_state": state.rng.bit_generator.state,
        "history": [asdict(h) for h in state.history],
        "best_genome": [list(inst.to_tuple()) for inst in state.best_genome],
        "best_fitness": state.best_fitness,
    }
    target.write_text(json.dumps(payload), encoding="utf-8")


def load_checkpoint(path: str | Path) -> EvolutionState:
    checkpoint = json.loads(Path(path).read_text(encoding="utf-8"))
    config = EvolutionConfig(**checkpoint["config"])
    rng = np.random.default_rng()
    rng.bit_generator.state = checkpoint["rng_state"]
    population = [[Instruction.from_tuple(row) for row in g] for g in checkpoint["population"]]
    history = [GenerationStats(**h) for h in checkpoint["history"]]
    best_genome = [Instruction.from_tuple(row) for row in checkpoint["best_genome"]]
    return EvolutionState(
        config=config,
        generation=int(checkpoint["generation"]),
        population=population,
        rng=rng,
        history=history,
        best_genome=best_genome,
        best_fitness=float(checkpoint["best_fitness"]),
    )


def run_evolution(
    config: EvolutionConfig | None = None,
    state: EvolutionState | None = None,
    on_generation: Callable[[EvolutionState, np.ndarray], None] | None = None,
) -> EvolutionState:
    if state is None:
        if config is None:
            config = EvolutionConfig()
        state = init_evolution(config)
    else:
        config = state.config

    benchmarks = list(get_benchmarks(config.benchmark_names).values())

    while state.generation < config.generations:
        gen = state.generation
        fitness = evaluate_population(
            state.population,
            config=config,
            generation=gen,
            rng=state.rng,
            benchmarks=benchmarks,
        )

        best_idx = int(np.argmax(fitness))
        gen_best_fit = float(fitness[best_idx])
        if gen_best_fit >= state.best_fitness:
            state.best_fitness = gen_best_fit
            state.best_genome = list(state.population[best_idx])

        stats = GenerationStats(
            generation=gen,
            mean_fitness=float(np.mean(fitness)),
            best_fitness=gen_best_fit,
            mean_length=float(np.mean([len(g) for g in state.population])),
            diversity=population_diversity(
                state.population,
                rng=state.rng,
                sample_size=config.diversity_sample_size,
                core_size=config.core_size,
            ),
            opcode_counts=opcode_distribution(state.population),
        )
        state.history.append(stats)

        if on_generation is not None:
            on_generation(state, fitness)

        # Advance to the next generation before checkpointing at state.generation.
        state.population = make_next_generation(state.population, fitness, config, state.rng)
        state.generation += 1

        if (
            config.checkpoint_every > 0
            and config.checkpoint_dir is not None
            and (
                state.generation % config.checkpoint_every == 0
                or state.generation == config.generations
            )
        ):
            ckpt_name = f"checkpoint_gen_{state.generation:04d}.json"
            save_checkpoint(Path(config.checkpoint_dir) / ckpt_name, state)

    return state
