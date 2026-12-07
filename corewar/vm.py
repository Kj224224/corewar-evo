"""Reference Python Core War virtual machine."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from corewar.isa import (
    COL_MODE_A,
    COL_MODE_B,
    COL_OP_A,
    COL_OP_B,
    COL_OPCODE,
    Instruction,
    Mode,
    Opcode,
)


@dataclass
class ProgramState:
    pid: int
    name: str
    start_addr: int
    processes: deque[int] = field(default_factory=deque)
    alive: bool = True
    survival_cycles: int = 0


@dataclass(frozen=True)
class BattleResult:
    winner: int | None  # Winning program index, or None on draw
    cycles_run: int
    survival_cycles: tuple[int, ...]
    territory: tuple[int, ...]  # Core cells owned per program
    alive_at_end: tuple[bool, ...]


class CoreVM:
    """Reference Core War VM with circular memory of shape ``(core_size, 5)``."""

    def __init__(self, core_size: int = 8000, max_processes: int = 8000) -> None:
        if core_size <= 0:
            raise ValueError(f"core_size must be positive, got {core_size}")
        if max_processes <= 0:
            raise ValueError(f"max_processes must be positive, got {max_processes}")

        self.core_size = int(core_size)
        self.max_processes = int(max_processes)
        self.core = np.zeros((self.core_size, 5), dtype=np.int32)
        self.owner = np.full(self.core_size, -1, dtype=np.int32)
        self.programs: list[ProgramState] = []
        self.cycles_run = 0

    def load_program(
        self,
        instructions: Sequence[Instruction],
        start_addr: int,
        name: str | None = None,
    ) -> int:
        if not instructions:
            raise ValueError("Cannot load an empty program.")

        pid = len(self.programs)
        base = start_addr % self.core_size
        for offset, inst in enumerate(instructions):
            addr = (base + offset) % self.core_size
            self.core[addr] = inst.to_tuple(self.core_size)
            self.owner[addr] = pid

        prog = ProgramState(
            pid=pid,
            name=name or f"P{pid}",
            start_addr=base,
            processes=deque([base]),
        )
        self.programs.append(prog)
        return pid

    def read_instruction(self, addr: int) -> Instruction:
        row = self.core[addr % self.core_size]
        return Instruction.from_tuple(row)

    def _resolve_addr(self, pc: int, mode: int, operand: int) -> int:
        n = self.core_size
        if mode == Mode.IMMEDIATE:
            return pc
        if mode == Mode.DIRECT:
            return (pc + operand) % n
        if mode == Mode.INDIRECT:
            ptr = (pc + operand) % n
            return (ptr + int(self.core[ptr, COL_OP_B])) % n
        raise ValueError(f"Unsupported addressing mode: {mode}")

    def step_program(self, pid: int) -> bool:
        prog = self.programs[pid]
        if not prog.alive or not prog.processes:
            prog.alive = False
            return False

        n = self.core_size
        pc = prog.processes.popleft()
        inst = self.core[pc]
        opcode = int(inst[COL_OPCODE])
        mode_a = int(inst[COL_MODE_A])
        op_a = int(inst[COL_OP_A])
        mode_b = int(inst[COL_MODE_B])
        op_b = int(inst[COL_OP_B])

        if opcode == Opcode.DAT:
            if not prog.processes:
                prog.alive = False
            return True

        if opcode == Opcode.MOV:
            dst = self._resolve_addr(pc, mode_b, op_b)
            if mode_a == Mode.IMMEDIATE:
                self.core[dst, COL_OP_B] = op_a % n
            else:
                src = self._resolve_addr(pc, mode_a, op_a)
                self.core[dst] = self.core[src].copy()
            self.owner[dst] = pid
            prog.processes.append((pc + 1) % n)
            return True

        if opcode == Opcode.ADD:
            dst = self._resolve_addr(pc, mode_b, op_b)
            if mode_a == Mode.IMMEDIATE:
                self.core[dst, COL_OP_B] = (int(self.core[dst, COL_OP_B]) + op_a) % n
            else:
                src = self._resolve_addr(pc, mode_a, op_a)
                src_a = int(self.core[src, COL_OP_A])
                src_b = int(self.core[src, COL_OP_B])
                self.core[dst, COL_OP_A] = (int(self.core[dst, COL_OP_A]) + src_a) % n
                self.core[dst, COL_OP_B] = (int(self.core[dst, COL_OP_B]) + src_b) % n
            self.owner[dst] = pid
            prog.processes.append((pc + 1) % n)
            return True

        if opcode == Opcode.SUB:
            dst = self._resolve_addr(pc, mode_b, op_b)
            if mode_a == Mode.IMMEDIATE:
                self.core[dst, COL_OP_B] = (int(self.core[dst, COL_OP_B]) - op_a) % n
            else:
                src = self._resolve_addr(pc, mode_a, op_a)
                src_a = int(self.core[src, COL_OP_A])
                src_b = int(self.core[src, COL_OP_B])
                self.core[dst, COL_OP_A] = (int(self.core[dst, COL_OP_A]) - src_a) % n
                self.core[dst, COL_OP_B] = (int(self.core[dst, COL_OP_B]) - src_b) % n
            self.owner[dst] = pid
            prog.processes.append((pc + 1) % n)
            return True

        if opcode == Opcode.JMP:
            target = self._resolve_addr(pc, mode_a, op_a)
            prog.processes.append(target)
            return True

        if opcode == Opcode.JMZ:
            target = self._resolve_addr(pc, mode_a, op_a)
            val_b = (
                op_b % n
                if mode_b == Mode.IMMEDIATE
                else int(self.core[self._resolve_addr(pc, mode_b, op_b), COL_OP_B])
            )
            prog.processes.append(target if val_b == 0 else (pc + 1) % n)
            return True

        if opcode == Opcode.JMN:
            target = self._resolve_addr(pc, mode_a, op_a)
            val_b = (
                op_b % n
                if mode_b == Mode.IMMEDIATE
                else int(self.core[self._resolve_addr(pc, mode_b, op_b), COL_OP_B])
            )
            prog.processes.append(target if val_b != 0 else (pc + 1) % n)
            return True

        if opcode == Opcode.DJN:
            target = self._resolve_addr(pc, mode_a, op_a)
            dst_b = self._resolve_addr(pc, mode_b, op_b)
            new_val = (int(self.core[dst_b, COL_OP_B]) - 1) % n
            self.core[dst_b, COL_OP_B] = new_val
            self.owner[dst_b] = pid
            prog.processes.append(target if new_val != 0 else (pc + 1) % n)
            return True

        if opcode == Opcode.SPL:
            target = self._resolve_addr(pc, mode_a, op_a)
            prog.processes.append((pc + 1) % n)
            if len(prog.processes) < self.max_processes:
                prog.processes.append(target)
            return True

        if opcode == Opcode.CMP:
            dst_b = self._resolve_addr(pc, mode_b, op_b)
            if mode_a == Mode.IMMEDIATE:
                val_b = op_b % n if mode_b == Mode.IMMEDIATE else int(self.core[dst_b, COL_OP_B])
                equal = (op_a % n) == (val_b % n)
            else:
                src_a = self._resolve_addr(pc, mode_a, op_a)
                equal = bool(np.array_equal(self.core[src_a], self.core[dst_b]))
            prog.processes.append((pc + 2) % n if equal else (pc + 1) % n)
            return True

        if opcode == Opcode.SLT:
            val_a = (
                op_a % n
                if mode_a == Mode.IMMEDIATE
                else int(self.core[self._resolve_addr(pc, mode_a, op_a), COL_OP_B])
            )
            val_b = (
                op_b % n
                if mode_b == Mode.IMMEDIATE
                else int(self.core[self._resolve_addr(pc, mode_b, op_b), COL_OP_B])
            )
            prog.processes.append((pc + 2) % n if val_a < val_b else (pc + 1) % n)
            return True

        raise ValueError(f"Unsupported opcode: {opcode}")

    def step_cycle(self) -> int:
        for prog in self.programs:
            if prog.alive:
                self.step_program(prog.pid)
                if prog.alive:
                    prog.survival_cycles += 1
        self.cycles_run += 1
        return sum(1 for prog in self.programs if prog.alive)

    def result(self) -> BattleResult:
        num_programs = len(self.programs)
        alive_flags = tuple(p.alive for p in self.programs)
        alive_pids = [p.pid for p in self.programs if p.alive]
        winner = alive_pids[0] if (num_programs > 1 and len(alive_pids) == 1) else None
        territory = tuple(int(np.sum(self.owner == pid)) for pid in range(num_programs))
        survival = tuple(p.survival_cycles for p in self.programs)
        return BattleResult(
            winner=winner,
            cycles_run=self.cycles_run,
            survival_cycles=survival,
            territory=territory,
            alive_at_end=alive_flags,
        )

    def run(self, max_cycles: int = 80_000) -> BattleResult:
        if not self.programs:
            raise ValueError("No programs loaded into CoreVM.")

        num_programs = len(self.programs)
        stop_threshold = 1 if num_programs > 1 else 0

        alive_count = sum(1 for p in self.programs if p.alive)
        while self.cycles_run < max_cycles and alive_count > stop_threshold:
            alive_count = self.step_cycle()

        return self.result()
