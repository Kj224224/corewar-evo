"""Unit tests for Stage 2 Numba battle runner and random placement."""

import numpy as np
import pytest

from corewar.assembler import assemble
from corewar.battle import place_programs_randomly, run_battle
from corewar.isa import Instruction, Mode, Opcode


def _random_program(rng: np.random.Generator, length: int, core_size: int) -> list[Instruction]:
    opcodes = list(Opcode)
    modes = list(Mode)
    prog: list[Instruction] = []
    for _ in range(length):
        prog.append(
            Instruction(
                opcode=opcodes[int(rng.integers(0, len(opcodes)))],
                mode_a=modes[int(rng.integers(0, len(modes)))],
                op_a=int(rng.integers(-core_size, core_size)),
                mode_b=modes[int(rng.integers(0, len(modes)))],
                op_b=int(rng.integers(-core_size, core_size)),
            )
        )
    return prog


def test_place_programs_non_overlapping_and_deterministic() -> None:
    programs = [[Instruction(Opcode.MOV, Mode.DIRECT, 0, Mode.DIRECT, 1)] * k for k in (4, 7, 5)]
    core_size = 30
    min_gap = 2

    s1 = place_programs_randomly(programs, core_size, np.random.default_rng(123), min_gap=min_gap)
    s2 = place_programs_randomly(programs, core_size, np.random.default_rng(123), min_gap=min_gap)
    assert s1 == s2

    occupied = set()
    for start, prog in zip(s1, programs, strict=True):
        for offset in range(len(prog) + min_gap):
            cell = (start + offset) % core_size
            assert cell not in occupied
            occupied.add(cell)


def test_place_programs_tight_fit_and_overflow() -> None:
    programs = [
        [Instruction(Opcode.JMP, Mode.DIRECT, 0, Mode.IMMEDIATE, 0)] * 5,
        [Instruction(Opcode.JMP, Mode.DIRECT, 0, Mode.IMMEDIATE, 0)] * 5,
    ]
    starts = place_programs_randomly(programs, core_size=10, rng=np.random.default_rng(0))
    assert (starts[1] - starts[0]) % 10 == 5

    with pytest.raises(ValueError):
        place_programs_randomly(programs, core_size=9, rng=np.random.default_rng(0))


def test_numba_matches_reference_vm_classic_and_multiplayer() -> None:
    dwarf = assemble(
        """
        ADD #4, 3
        MOV 2, @2
        JMP -2
        DAT #0, #0
        """
    )
    imp = assemble("MOV 0, 1")
    replicator = assemble(
        """
        SPL 2
        JMP -1
        MOV 0, 1
        """
    )

    for seed in range(5):
        rng = np.random.default_rng(seed)
        starts = place_programs_randomly(
            [dwarf, imp, replicator], core_size=400, rng=rng, min_gap=10
        )
        res_py = run_battle(
            [dwarf, imp, replicator],
            core_size=400,
            max_cycles=1500,
            max_processes=64,
            start_addrs=starts,
            use_numba=False,
        )
        res_nb = run_battle(
            [dwarf, imp, replicator],
            core_size=400,
            max_cycles=1500,
            max_processes=64,
            start_addrs=starts,
            use_numba=True,
        )
        assert res_nb == res_py


def test_numba_matches_reference_vm_random_programs() -> None:
    rng = np.random.default_rng(42)
    core_size = 120
    for _ in range(30):
        num_progs = int(rng.integers(2, 5))
        progs = [
            _random_program(rng, int(rng.integers(3, 15)), core_size) for _ in range(num_progs)
        ]
        starts = place_programs_randomly(progs, core_size=core_size, rng=rng, min_gap=1)
        res_py = run_battle(
            progs,
            core_size=core_size,
            max_cycles=400,
            max_processes=32,
            start_addrs=starts,
            use_numba=False,
        )
        res_nb = run_battle(
            progs,
            core_size=core_size,
            max_cycles=400,
            max_processes=32,
            start_addrs=starts,
            use_numba=True,
        )
        assert res_nb == res_py
