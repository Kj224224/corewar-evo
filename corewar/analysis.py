"""Analysis, plotting, top-program extraction, and GIF battle replay tools."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from corewar.assembler import disassemble
from corewar.battle import place_programs_randomly, run_battle
from corewar.benchmarks import get_benchmarks
from corewar.isa import OPCODE_NAMES, Instruction
from corewar.vm import BattleResult, CoreVM

plt.switch_backend("Agg")


def load_metrics_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for csv_row in reader:
            row: dict[str, Any] = {
                "condition_id": csv_row["condition_id"],
                "core_size": int(csv_row["core_size"]),
                "mutation_rate": float(csv_row["mutation_rate"]),
                "environment": csv_row["environment"],
                "seed": int(csv_row["seed"]),
                "generation": int(csv_row["generation"]),
                "mean_fitness": float(csv_row["mean_fitness"]),
                "best_fitness": float(csv_row["best_fitness"]),
                "best_bench_fitness": float(csv_row["best_bench_fitness"]),
                "top5_bench_fitness": float(csv_row["top5_bench_fitness"]),
                "mean_length": float(csv_row["mean_length"]),
                "diversity": float(csv_row["diversity"]),
                "novelty": float(csv_row["novelty"]),
                "unique_behaviors": int(csv_row["unique_behaviors"]),
                "cumulative_behaviors": int(csv_row["cumulative_behaviors"]),
            }
            for op_name in OPCODE_NAMES.values():
                key = f"frac_{op_name}"
                if key in csv_row:
                    row[key] = float(csv_row[key])
            rows.append(row)
    return rows


def _group_series(
    rows: list[dict[str, Any]],
    metric: str,
) -> dict[tuple[int, str, float], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    buckets: dict[tuple[int, str, float], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        key = (row["core_size"], row["environment"], row["mutation_rate"])
        buckets[key][row["generation"]].append(float(row[metric]))

    aggregated: dict[tuple[int, str, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, by_gen in buckets.items():
        gens = np.array(sorted(by_gen.keys()), dtype=np.int32)
        means = np.array([np.mean(by_gen[int(g)]) for g in gens], dtype=np.float64)
        stds = np.array([np.std(by_gen[int(g)]) for g in gens], dtype=np.float64)
        aggregated[key] = (gens, means, stds)
    return aggregated


def _plot_condition_grid(
    rows: list[dict[str, Any]],
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
    ylim: tuple[float, float] | None = None,
) -> Path:
    core_sizes = sorted({r["core_size"] for r in rows})
    environments = sorted({r["environment"] for r in rows})
    mut_rates = sorted({r["mutation_rate"] for r in rows})
    series = _group_series(rows, metric)

    nrows = max(1, len(core_sizes))
    ncols = max(1, len(environments))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), sharex=True, sharey=True, squeeze=False
    )
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, max(1, len(mut_rates))))

    for r_idx, core_size in enumerate(core_sizes):
        for c_idx, env in enumerate(environments):
            ax = axes[r_idx][c_idx]
            for m_idx, mut in enumerate(mut_rates):
                key = (core_size, env, mut)
                if key not in series:
                    continue
                gens, mean, std = series[key]
                color = colors[m_idx]
                ax.plot(gens, mean, label=f"mut={mut:.2g}", color=color, linewidth=1.8)
                ax.fill_between(gens, mean - std, mean + std, color=color, alpha=0.18)

            ax.set_title(f"core={core_size} | {env}", fontsize=10)
            ax.grid(alpha=0.25, linestyle="--")
            if ylim is not None:
                ax.set_ylim(*ylim)
            if r_idx == nrows - 1:
                ax.set_xlabel("Generation")
            if c_idx == 0:
                ax.set_ylabel(ylabel)
            if r_idx == 0 and c_idx == ncols - 1:
                ax.legend(loc="best", fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_novelty_panels(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    core_sizes = sorted({r["core_size"] for r in rows})
    environments = sorted({r["environment"] for r in rows})
    mut_rates = sorted({r["mutation_rate"] for r in rows})
    nov_series = _group_series(rows, "novelty")
    cum_series = _group_series(rows, "cumulative_behaviors")

    nrows = max(1, len(core_sizes))
    fig, axes = plt.subplots(nrows, 2, figsize=(11.0, 3.8 * nrows), sharex=True, squeeze=False)
    env_colors = {
        "static": "#1f77b4",
        "changing": "#d62728",
        "coevolution": "#2ca02c",
    }
    linestyles = ["-", "--", ":"]

    for r_idx, core_size in enumerate(core_sizes):
        ax_nov = axes[r_idx][0]
        ax_cum = axes[r_idx][1]
        for env in environments:
            color = env_colors.get(env, "#555555")
            for m_idx, mut in enumerate(mut_rates):
                key = (core_size, env, mut)
                if key not in nov_series:
                    continue
                ls = linestyles[m_idx % len(linestyles)]
                label = f"{env}, mut={mut:.2g}"

                g1, m1, s1 = nov_series[key]
                ax_nov.plot(g1, m1, color=color, linestyle=ls, linewidth=1.6, label=label)
                ax_nov.fill_between(
                    g1, np.maximum(0.0, m1 - s1), np.minimum(1.0, m1 + s1), color=color, alpha=0.10
                )

                g2, m2, s2 = cum_series[key]
                ax_cum.plot(g2, m2, color=color, linestyle=ls, linewidth=1.6, label=label)
                ax_cum.fill_between(g2, np.maximum(0.0, m2 - s2), m2 + s2, color=color, alpha=0.10)

        ax_nov.set_title(f"Behavioral Novelty Rate (core={core_size})", fontsize=10)
        ax_nov.set_ylabel("Novelty fraction")
        ax_nov.set_ylim(0.0, 1.05)
        ax_nov.grid(alpha=0.25, linestyle="--")

        ax_cum.set_title(f"Cumulative Unique Behaviors (core={core_size})", fontsize=10)
        ax_cum.set_ylabel("Unique signatures")
        ax_cum.grid(alpha=0.25, linestyle="--")

        if r_idx == nrows - 1:
            ax_nov.set_xlabel("Generation")
            ax_cum.set_xlabel("Generation")

    axes[0][1].legend(loc="upper left", fontsize=7, ncol=2)
    fig.suptitle(
        "Behavioral Novelty & Cumulative Discovery (mean ± std across seeds)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_opcode_usage(
    rows: list[dict[str, Any]],
    output_path: Path,
    target_mut_rate: float | None = None,
) -> Path:
    core_sizes = sorted({r["core_size"] for r in rows})
    environments = sorted({r["environment"] for r in rows})
    mut_rates = sorted({r["mutation_rate"] for r in rows})
    mut = target_mut_rate if target_mut_rate in mut_rates else mut_rates[len(mut_rates) // 2]

    filtered = [r for r in rows if abs(r["mutation_rate"] - mut) < 1e-9]
    op_names = list(OPCODE_NAMES.values())

    nrows = max(1, len(core_sizes))
    ncols = max(1, len(environments))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), sharex=True, sharey=True, squeeze=False
    )
    palette = plt.cm.tab20(np.linspace(0.0, 0.95, len(op_names)))

    for r_idx, core_size in enumerate(core_sizes):
        for c_idx, env in enumerate(environments):
            ax = axes[r_idx][c_idx]
            sub = [r for r in filtered if r["core_size"] == core_size and r["environment"] == env]
            gens = sorted({r["generation"] for r in sub})
            if not gens:
                continue
            for o_idx, op_name in enumerate(op_names):
                col = f"frac_{op_name}"
                means = [np.mean([r[col] for r in sub if r["generation"] == g]) for g in gens]
                ax.plot(gens, means, label=op_name, color=palette[o_idx], linewidth=1.4)

            ax.set_title(f"core={core_size} | {env} (mut={mut:.2g})", fontsize=10)
            ax.set_ylim(0.0, 0.45)
            ax.grid(alpha=0.25, linestyle="--")
            if r_idx == nrows - 1:
                ax.set_xlabel("Generation")
            if c_idx == 0:
                ax.set_ylabel("Mean instruction fraction")
            if r_idx == 0 and c_idx == ncols - 1:
                ax.legend(loc="upper right", fontsize=7, ncol=2)

    fig.suptitle(
        f"Opcode Usage Over Time (mean across seeds, mutation_rate={mut:.2g})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def generate_all_plots(
    csv_path: str | Path,
    figures_dir: str | Path,
) -> list[Path]:
    rows = load_metrics_csv(csv_path)
    out_dir = Path(figures_dir)

    paths: list[Path] = []
    paths.append(
        _plot_condition_grid(
            rows=rows,
            metric="best_bench_fitness",
            ylabel="Best fitness vs. benchmarks",
            title="Best Benchmark Fitness Over Generations (mean ± std across seeds)",
            output_path=out_dir / "fitness_curves.png",
            ylim=(0.35, 1.25),
        )
    )
    paths.append(
        _plot_condition_grid(
            rows=rows,
            metric="diversity",
            ylabel="Mean normalized edit distance",
            title="Genotypic Diversity Over Time (mean ± std across seeds)",
            output_path=out_dir / "diversity_over_time.png",
            ylim=(0.0, 1.05),
        )
    )
    paths.append(plot_novelty_panels(rows=rows, output_path=out_dir / "novelty_over_time.png"))
    paths.append(plot_opcode_usage(rows=rows, output_path=out_dir / "opcode_usage_over_time.png"))
    return paths


_OWNER_COLORS = np.array(
    [
        [56, 152, 236],  # P0: blue
        [235, 98, 72],  # P1: coral
        [72, 199, 142],  # P2: green
        [182, 118, 240],  # P3: purple
    ],
    dtype=np.uint8,
)
_PC_COLORS = np.array(
    [
        [170, 245, 255],  # P0 active PC
        [255, 235, 130],  # P1 active PC
        [180, 255, 210],  # P2 active PC
        [235, 200, 255],  # P3 active PC
    ],
    dtype=np.uint8,
)
_UNOWNED_COLOR = np.array([24, 28, 36], dtype=np.uint8)


def _grid_dimensions(core_size: int) -> tuple[int, int]:
    cols = int(math.ceil(math.sqrt(core_size)))
    # Prefer exact divisors near sqrt(core_size) for rectangular layouts without padding.
    for c in range(cols, min(core_size, cols + 40) + 1):
        if core_size % c == 0:
            cols = c
            break
    rows = int(math.ceil(core_size / cols))
    return rows, cols


def _render_core_frame(vm: CoreVM, rows: int, cols: int, scale: int) -> Image.Image:
    total = rows * cols
    rgb = np.zeros((total, 3), dtype=np.uint8)
    rgb[: vm.core_size] = _UNOWNED_COLOR

    for pid in range(len(vm.programs)):
        color = _OWNER_COLORS[pid % len(_OWNER_COLORS)]
        mask = vm.owner == pid
        rgb[: vm.core_size][mask] = color

    for prog in vm.programs:
        if prog.alive and prog.processes:
            pc_color = _PC_COLORS[prog.pid % len(_PC_COLORS)]
            for pc in prog.processes:
                rgb[pc % vm.core_size] = pc_color

    grid = rgb.reshape((rows, cols, 3))
    img = Image.fromarray(grid, mode="RGB")
    if scale > 1:
        img = img.resize((cols * scale, rows * scale), resample=Image.Resampling.NEAREST)
    return img


def render_battle_gif(
    programs: Sequence[Sequence[Instruction]],
    output_path: str | Path,
    core_size: int = 400,
    max_cycles: int = 800,
    max_processes: int = 200,
    start_addrs: Sequence[int] | None = None,
    seed: int = 0,
    sample_every: int = 5,
    duration_ms: int = 70,
    scale: int = 8,
) -> tuple[BattleResult, Path]:
    if not programs:
        raise ValueError("Must provide at least one program.")

    if start_addrs is None:
        rng = np.random.default_rng(seed)
        starts = place_programs_randomly(programs, core_size=core_size, rng=rng, min_gap=10)
    else:
        starts = [addr % core_size for addr in start_addrs]

    vm = CoreVM(core_size=core_size, max_processes=max_processes)
    for pid, (prog, start) in enumerate(zip(programs, starts, strict=True)):
        vm.load_program(prog, start_addr=start, name=f"P{pid}")

    rows, cols = _grid_dimensions(core_size)
    frames: list[Image.Image] = [_render_core_frame(vm, rows, cols, scale)]

    num_programs = len(programs)
    stop_threshold = 1 if num_programs > 1 else 0
    alive_count = sum(1 for p in vm.programs if p.alive)

    while vm.cycles_run < max_cycles and alive_count > stop_threshold:
        alive_count = vm.step_cycle()
        if (
            vm.cycles_run % sample_every == 0
            or alive_count <= stop_threshold
            or vm.cycles_run == max_cycles
        ):
            frames.append(_render_core_frame(vm, rows, cols, scale))

    result = vm.result()

    gif_path = Path(output_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return result, gif_path


def extract_and_save_top_programs(
    genomes_path: str | Path,
    output_path: str | Path,
    top_k: int = 5,
    eval_battles_per_bench: int = 10,
    seed: int = 0,
) -> list[dict[str, Any]]:
    records = json.loads(Path(genomes_path).read_text(encoding="utf-8"))
    benchmarks = get_benchmarks()
    rng = np.random.default_rng(seed)

    # Deduplicate by disassembled text while keeping highest observed fitness
    best_by_asm: dict[str, dict[str, Any]] = {}
    for rec in sorted(records, key=lambda r: float(r["best_bench_fitness"]), reverse=True):
        asm = rec["assembly"].strip()
        if asm not in best_by_asm:
            best_by_asm[asm] = rec

    top_records = list(best_by_asm.values())[:top_k]
    enriched: list[dict[str, Any]] = []
    lines: list[str] = [
        "; Top Evolved Core War Programs",
        "; Generated from sweep results; add your behavioral annotations below.",
        "",
    ]

    for rank, rec in enumerate(top_records, start=1):
        prog = [Instruction.from_tuple(row) for row in rec["best_genome"]]
        core_size = int(rec["core_size"])

        wins = 0
        draws = 0
        losses = 0
        per_bench_summary: list[str] = []
        for bname, bprog in benchmarks.items():
            bw, bd, bl = 0, 0, 0
            for _ in range(eval_battles_per_bench):
                res = run_battle(
                    [prog, bprog],
                    core_size=core_size,
                    max_cycles=16000,
                    max_processes=min(1000, core_size),
                    rng=rng,
                    min_gap=10,
                )
                if res.winner == 0:
                    bw += 1
                elif res.winner is None:
                    bd += 1
                else:
                    bl += 1
            wins += bw
            draws += bd
            losses += bl
            per_bench_summary.append(f"{bname}: {bw}W/{bd}D/{bl}L")

        clean_asm = disassemble(prog, core_size=core_size)
        summary = {
            "rank": rank,
            "condition_id": rec["condition_id"],
            "core_size": core_size,
            "mutation_rate": rec["mutation_rate"],
            "environment": rec["environment"],
            "seed": rec["seed"],
            "reported_bench_fitness": rec["best_bench_fitness"],
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "per_benchmark": per_bench_summary,
            "assembly": clean_asm,
            "genome": prog,
        }
        enriched.append(summary)

        lines.append(
            f"; === Rank #{rank} | {rec['condition_id']} (seed={rec['seed']}) | "
            f"bench_fitness={rec['best_bench_fitness']:.3f} | "
            f"eval={wins}W/{draws}D/{losses}L ==="
        )
        lines.append(f"; Benchmark breakdown: {', '.join(per_bench_summary)}")
        lines.append("; Notes (to be filled in by author): <describe strategy and vulnerabilities>")
        lines.append(clean_asm)
        lines.append("")

    report_path = Path(output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return enriched
