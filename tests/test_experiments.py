"""Unit tests for Stage 4 behavioral novelty and experiment sweep runner."""

import csv
import json
from pathlib import Path

from corewar.assembler import assemble
from corewar.experiments import SweepConfig, run_sweep
from corewar.novelty import NoveltyTracker, compute_behavior_signatures


def test_behavior_signatures_and_novelty_tracker() -> None:
    imp = assemble("MOV 0, 1")
    dwarf = assemble("ADD #4, 3\nMOV 2, @2\nJMP -2\nDAT #0, #0")
    duck = assemble("JMP 0")
    duck_with_dead_code = assemble("JMP 0\nMOV 0, 1\nADD #5, 2")
    dead = assemble("DAT #0, #0")

    sigs = compute_behavior_signatures(
        [imp, dwarf, duck, duck_with_dead_code, dead],
        core_size=400,
        max_processes=100,
        probe_cycles=200,
    )
    # Imp, Dwarf, Duck, and Dead must have distinct behavioral signatures
    assert len({sigs[0], sigs[1], sigs[2], sigs[4]}) == 4
    # Dead code after JMP 0 should produce the same behavior as plain JMP 0
    assert sigs[2] == sigs[3]

    tracker = NoveltyTracker()
    nov1, uniq1, cum1 = tracker.update([sigs[0], sigs[1], sigs[2], sigs[3]])
    assert nov1 == 1.0
    assert uniq1 == 3
    assert cum1 == 3

    nov2, uniq2, cum2 = tracker.update([sigs[0], sigs[2], sigs[4]])
    assert abs(nov2 - (1.0 / 3.0)) < 1e-9
    assert uniq2 == 3
    assert cum2 == 4


def test_sweep_runner_produces_csv_and_genomes(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mini_sweep.json"
    out_dir = tmp_path / "out"
    cfg_data = {
        "output_dir": str(out_dir),
        "core_sizes": [200],
        "mutation_rates": [0.1],
        "environments": ["static", "changing", "coevolution"],
        "seeds": [0, 1],
        "pop_size": 12,
        "generations": 3,
        "max_len": 15,
        "init_min_len": 3,
        "init_max_len": 6,
        "max_cycles": 300,
        "max_processes": 32,
        "opponents_per_eval": 2,
        "rotation_period": 2,
        "diversity_sample_size": 6,
        "probe_cycles": 100,
        "bench_eval_top_k": 3,
        "bench_eval_repeats": 1,
    }
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    sweep = SweepConfig.from_file(cfg_path)
    csv_path, genomes_path = run_sweep(sweep, verbose=False)

    assert csv_path.exists()
    assert genomes_path.exists()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # 3 environments * 2 seeds * 3 generations = 18 rows
    assert len(rows) == 18
    assert "novelty" in rows[0]
    assert "best_bench_fitness" in rows[0]
    assert "frac_MOV" in rows[0]

    genomes = json.loads(genomes_path.read_text(encoding="utf-8"))
    assert len(genomes) == 6
    assert all(g["assembly"] for g in genomes)
