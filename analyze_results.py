"""CLI script to generate plots, top-5 evolved assemblies, and a battle GIF."""

from __future__ import annotations

import argparse
from pathlib import Path

from corewar.analysis import (
    extract_and_save_top_programs,
    generate_all_plots,
    render_battle_gif,
)
from corewar.benchmarks import get_benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Core War sweep results, plot figures, and export top programs."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("results/sweep_metrics.csv"),
        help="Path to sweep_metrics.csv.",
    )
    parser.add_argument(
        "--genomes",
        type=Path,
        default=Path("results/best_genomes.json"),
        help="Path to best_genomes.json.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("figures"),
        help="Directory to write PNG figures and battle replay GIF.",
    )
    parser.add_argument(
        "--top-out",
        type=Path,
        default=Path("results/top5_programs.txt"),
        help="Path to write formatted top-5 evolved assemblies.",
    )
    args = parser.parse_args()
    plot_paths = generate_all_plots(args.csv, args.figures_dir)
    for p in plot_paths:
        print(f"Saved plot: {p}")

    top_items = extract_and_save_top_programs(args.genomes, args.top_out, top_k=5)
    print(f"Saved top 5 programs to: {args.top_out}")
    print("\n" + Path(args.top_out).read_text(encoding="utf-8"))

    if top_items:
        best_prog = top_items[0]["genome"]
        dwarf = get_benchmarks(["dwarf"])["dwarf"]
        gif_res, gif_path = render_battle_gif(
            [best_prog, dwarf],
            output_path=args.figures_dir / "top1_vs_dwarf.gif",
            core_size=400,
            max_cycles=600,
            max_processes=200,
            seed=42,
            sample_every=4,
            duration_ms=70,
            scale=12,
        )
        print(
            f"Saved replay GIF: {gif_path} "
            f"(winner={gif_res.winner}, cycles={gif_res.cycles_run}, "
            f"territory={gif_res.territory})"
        )


if __name__ == "__main__":
    main()
