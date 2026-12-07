"""Unit tests for Stage 5 analysis plots, GIF replay, and top-5 program export."""

from pathlib import Path

from PIL import GifImagePlugin, Image

from corewar.analysis import (
    extract_and_save_top_programs,
    generate_all_plots,
    render_battle_gif,
)
from corewar.benchmarks import get_benchmarks
from corewar.experiments import SweepConfig, run_sweep


def test_analysis_plots_top5_and_gif(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    figs_dir = tmp_path / "figures"
    sweep = SweepConfig(
        output_dir=str(out_dir),
        core_sizes=[200],
        mutation_rates=[0.1],
        environments=["static", "changing"],
        seeds=[0, 1],
        pop_size=10,
        generations=3,
        max_len=12,
        init_min_len=3,
        init_max_len=6,
        max_cycles=300,
        max_processes=32,
        opponents_per_eval=2,
        rotation_period=2,
        diversity_sample_size=5,
        probe_cycles=100,
        bench_eval_top_k=3,
        bench_eval_repeats=1,
    )
    csv_path, genomes_path = run_sweep(sweep, verbose=False)

    plot_paths = generate_all_plots(csv_path, figs_dir)
    assert len(plot_paths) == 4
    for p in plot_paths:
        assert p.exists()
        assert p.stat().st_size > 1000

    top_path = out_dir / "top5.txt"
    top = extract_and_save_top_programs(
        genomes_path, top_path, top_k=5, eval_battles_per_bench=2, seed=0
    )
    assert len(top) >= 1
    assert top_path.exists()
    assert "Notes (to be filled in by author)" in top_path.read_text(encoding="utf-8")

    benches = get_benchmarks(["imp", "dwarf"])
    gif_res, gif_path = render_battle_gif(
        [benches["dwarf"], benches["imp"]],
        output_path=figs_dir / "test_battle.gif",
        core_size=100,
        max_cycles=120,
        max_processes=32,
        seed=0,
        sample_every=5,
        scale=4,
    )
    assert gif_path.exists()
    assert gif_res.cycles_run > 0
    with Image.open(gif_path) as im:
        assert isinstance(im, GifImagePlugin.GifImageFile)
        assert im.is_animated
        assert im.n_frames >= 2
