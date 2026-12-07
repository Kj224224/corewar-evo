"""Unit tests for classic benchmark warriors."""

from corewar.battle import run_battle
from corewar.benchmarks import get_benchmarks


def test_all_benchmarks_survive_solo() -> None:
    benchmarks = get_benchmarks()
    assert set(benchmarks.keys()) == {
        "imp",
        "dwarf",
        "stone",
        "scanner",
        "imp_ring",
        "imp_dwarf",
    }
    for name, prog in benchmarks.items():
        res = run_battle([prog], core_size=400, max_cycles=500, max_processes=200, start_addrs=[0])
        assert res.alive_at_end == (True,), f"Benchmark {name} died solo!"
        assert res.survival_cycles == (500,)
