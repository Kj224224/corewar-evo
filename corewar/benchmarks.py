"""Classic Core War benchmark warriors for evaluation and changing environments."""

from __future__ import annotations

from corewar.assembler import assemble
from corewar.isa import Instruction

BENCHMARK_SOURCES: dict[str, str] = {
    "imp": """
        ; Mobile copier: advances one cell per cycle
        MOV 0, 1
    """,
    "dwarf": """
        ; Classic mod-4 bomber
        loop: ADD #4, 3
              MOV 2, @2
              JMP loop
              DAT #0, #0
    """,
    "stone": """
        ; Compact mod-12 bomber
        loop: MOV bomb, @bomb
              ADD #12, bomb
              JMP loop
        bomb: DAT #0, #12
    """,
    "scanner": """
        ; Steps by 8 looking for non-empty cells, wraps safely before hitting self
        step:   ADD #8, ptr
                ADD #8, guard
                SLT ptr, guard
                JMP reset
        scan:   CMP @ptr, empty
                JMP attack
                JMP step
        attack: MOV bomb, @ptr
                JMP step
        reset:  MOV #20, ptr
                MOV #40, guard
                JMP scan
        bomb:   DAT #0, #0
        empty:  DAT #0, #0
        ptr:    DAT #0, #20
        guard:  DAT #0, #40
    """,
    "imp_ring": """
        ; Continuously spawns new Imp processes
        SPL 2
        JMP -1
        MOV 0, 1
    """,
    "imp_dwarf": """
        ; Hybrid bomber + Imp spawner
              SPL imp
        loop: ADD #4, bomb
              MOV bomb, @bomb
              JMP loop
        bomb: DAT #0, #0
        imp:  MOV 0, 1
    """,
}


def get_benchmarks(names: list[str] | None = None) -> dict[str, list[Instruction]]:
    selected = list(BENCHMARK_SOURCES.keys()) if names is None else names
    out: dict[str, list[Instruction]] = {}
    for name in selected:
        if name not in BENCHMARK_SOURCES:
            available = list(BENCHMARK_SOURCES)
            raise KeyError(f"Unknown benchmark warrior {name!r}. Available: {available}")
        out[name] = assemble(BENCHMARK_SOURCES[name])
    return out
