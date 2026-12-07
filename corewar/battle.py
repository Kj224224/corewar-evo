"""Fast Numba-accelerated battle runner and random non-overlapping placement."""

from __future__ import annotations

from collections.abc import Sequence

import numba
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
from corewar.vm import BattleResult, CoreVM

_OP_DAT = int(Opcode.DAT)
_OP_MOV = int(Opcode.MOV)
_OP_ADD = int(Opcode.ADD)
_OP_SUB = int(Opcode.SUB)
_OP_JMP = int(Opcode.JMP)
_OP_JMZ = int(Opcode.JMZ)
_OP_JMN = int(Opcode.JMN)
_OP_DJN = int(Opcode.DJN)
_OP_SPL = int(Opcode.SPL)
_OP_CMP = int(Opcode.CMP)
_OP_SLT = int(Opcode.SLT)

_MODE_IMM = int(Mode.IMMEDIATE)
_MODE_DIR = int(Mode.DIRECT)
_MODE_IND = int(Mode.INDIRECT)


def place_programs_randomly(
    programs: Sequence[Sequence[Instruction]],
    core_size: int,
    rng: np.random.Generator,
    min_gap: int = 0,
) -> list[int]:
    """Choose uniformly non-overlapping start addresses on a circular core.

    Uses exact stars-and-bars partitioning of free space after shuffling
    program order and applying a random global rotation.
    """
    num_programs = len(programs)
    if num_programs == 0:
        raise ValueError("Must provide at least one program.")
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")

    lengths = [len(p) for p in programs]
    if any(length == 0 for length in lengths):
        raise ValueError("Programs cannot be empty.")

    required = sum(length + min_gap for length in lengths)
    if required > core_size:
        raise ValueError(
            f"Programs + min_gap require {required} cells, exceeding core_size={core_size}."
        )

    free_cells = core_size - required
    order = rng.permutation(num_programs)

    if num_programs == 1:
        gaps = [free_cells]
    else:
        cuts = np.sort(
            rng.choice(free_cells + num_programs - 1, size=num_programs - 1, replace=False)
        )
        gaps = []
        prev = -1
        for cut in cuts:
            gaps.append(int(cut - prev - 1))
            prev = int(cut)
        gaps.append(int((free_cells + num_programs - 1) - prev - 1))

    cursor = int(rng.integers(0, core_size))
    starts = [0] * num_programs
    for slot_idx, pid in enumerate(order):
        starts[int(pid)] = cursor % core_size
        cursor += lengths[int(pid)] + min_gap + gaps[slot_idx]

    return starts


def pack_programs(
    programs: Sequence[Sequence[Instruction]],
    core_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_programs = len(programs)
    lengths = np.array([len(p) for p in programs], dtype=np.int32)
    offsets = np.zeros(num_programs, dtype=np.int32)
    if num_programs > 1:
        offsets[1:] = np.cumsum(lengths[:-1], dtype=np.int32)

    total_instrs = int(np.sum(lengths))
    instrs = np.empty((total_instrs, 5), dtype=np.int32)
    idx = 0
    for prog in programs:
        for inst in prog:
            instrs[idx, COL_OPCODE] = int(inst.opcode)
            instrs[idx, COL_MODE_A] = int(inst.mode_a)
            instrs[idx, COL_OP_A] = int(inst.op_a) % core_size
            instrs[idx, COL_MODE_B] = int(inst.mode_b)
            instrs[idx, COL_OP_B] = int(inst.op_b) % core_size
            idx += 1
    return instrs, offsets, lengths


@numba.njit(cache=True)
def _resolve_addr_nb(core: np.ndarray, pc: int, mode: int, operand: int, n: int) -> int:
    if mode == _MODE_IMM:
        return pc
    if mode == _MODE_DIR:
        return (pc + operand) % n
    ptr = (pc + operand) % n
    return (ptr + core[ptr, COL_OP_B]) % n


@numba.njit(cache=True)
def _run_battle_in_buffers(
    core: np.ndarray,
    owner: np.ndarray,
    queues: np.ndarray,
    q_head: np.ndarray,
    q_tail: np.ndarray,
    q_len: np.ndarray,
    alive: np.ndarray,
    survival: np.ndarray,
    num_programs: int,
    core_size: int,
    max_processes: int,
    max_cycles: int,
) -> tuple[int, int]:
    """Execute battle loop on preallocated buffers to avoid per-battle allocations."""
    n = core_size
    stop_threshold = 1 if num_programs > 1 else 0
    alive_count = num_programs
    cycles_run = 0

    while cycles_run < max_cycles and alive_count > stop_threshold:
        for pid in range(num_programs):
            if alive[pid] == 0:
                continue
            if q_len[pid] == 0:
                alive[pid] = 0
                alive_count -= 1
                continue

            head = q_head[pid]
            pc = queues[pid, head]
            q_head[pid] = (head + 1) % max_processes
            q_len[pid] -= 1

            opcode = core[pc, COL_OPCODE]
            mode_a = core[pc, COL_MODE_A]
            op_a = core[pc, COL_OP_A]
            mode_b = core[pc, COL_MODE_B]
            op_b = core[pc, COL_OP_B]

            if opcode == _OP_DAT:
                if q_len[pid] == 0:
                    alive[pid] = 0
                    alive_count -= 1
                else:
                    survival[pid] += 1
                continue

            if opcode == _OP_MOV:
                dst = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                if mode_a == _MODE_IMM:
                    core[dst, COL_OP_B] = op_a % n
                else:
                    src = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                    c0 = core[src, 0]
                    c1 = core[src, 1]
                    c2 = core[src, 2]
                    c3 = core[src, 3]
                    c4 = core[src, 4]
                    core[dst, 0] = c0
                    core[dst, 1] = c1
                    core[dst, 2] = c2
                    core[dst, 3] = c3
                    core[dst, 4] = c4
                owner[dst] = pid
                next_pc = (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_ADD:
                dst = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                if mode_a == _MODE_IMM:
                    core[dst, COL_OP_B] = (core[dst, COL_OP_B] + op_a) % n
                else:
                    src = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                    src_a = core[src, COL_OP_A]
                    src_b = core[src, COL_OP_B]
                    core[dst, COL_OP_A] = (core[dst, COL_OP_A] + src_a) % n
                    core[dst, COL_OP_B] = (core[dst, COL_OP_B] + src_b) % n
                owner[dst] = pid
                next_pc = (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_SUB:
                dst = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                if mode_a == _MODE_IMM:
                    core[dst, COL_OP_B] = (core[dst, COL_OP_B] - op_a + n) % n
                else:
                    src = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                    src_a = core[src, COL_OP_A]
                    src_b = core[src, COL_OP_B]
                    core[dst, COL_OP_A] = (core[dst, COL_OP_A] - src_a + n) % n
                    core[dst, COL_OP_B] = (core[dst, COL_OP_B] - src_b + n) % n
                owner[dst] = pid
                next_pc = (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_JMP:
                target = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                tail = q_tail[pid]
                queues[pid, tail] = target
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_JMZ:
                target = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                if mode_b == _MODE_IMM:
                    val_b = op_b % n
                else:
                    addr_b = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                    val_b = core[addr_b, COL_OP_B]
                next_pc = target if val_b == 0 else (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_JMN:
                target = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                if mode_b == _MODE_IMM:
                    val_b = op_b % n
                else:
                    addr_b = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                    val_b = core[addr_b, COL_OP_B]
                next_pc = target if val_b != 0 else (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_DJN:
                target = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                dst_b = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                new_val = (core[dst_b, COL_OP_B] - 1 + n) % n
                core[dst_b, COL_OP_B] = new_val
                owner[dst_b] = pid
                next_pc = target if new_val != 0 else (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_SPL:
                target = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                next_pc = (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1
                if q_len[pid] < max_processes:
                    tail2 = q_tail[pid]
                    queues[pid, tail2] = target
                    q_tail[pid] = (tail2 + 1) % max_processes
                    q_len[pid] += 1

            elif opcode == _OP_CMP:
                dst_b = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                if mode_a == _MODE_IMM:
                    val_b = op_b % n if mode_b == _MODE_IMM else core[dst_b, COL_OP_B]
                    equal = (op_a % n) == (val_b % n)
                else:
                    src_a = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                    equal = (
                        core[src_a, 0] == core[dst_b, 0]
                        and core[src_a, 1] == core[dst_b, 1]
                        and core[src_a, 2] == core[dst_b, 2]
                        and core[src_a, 3] == core[dst_b, 3]
                        and core[src_a, 4] == core[dst_b, 4]
                    )
                next_pc = (pc + 2) % n if equal else (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            elif opcode == _OP_SLT:
                if mode_a == _MODE_IMM:
                    val_a = op_a % n
                else:
                    addr_a = _resolve_addr_nb(core, pc, mode_a, op_a, n)
                    val_a = core[addr_a, COL_OP_B]
                if mode_b == _MODE_IMM:
                    val_b = op_b % n
                else:
                    addr_b = _resolve_addr_nb(core, pc, mode_b, op_b, n)
                    val_b = core[addr_b, COL_OP_B]
                next_pc = (pc + 2) % n if val_a < val_b else (pc + 1) % n
                tail = q_tail[pid]
                queues[pid, tail] = next_pc
                q_tail[pid] = (tail + 1) % max_processes
                q_len[pid] += 1

            survival[pid] += 1

        cycles_run += 1

    winner = -1
    if num_programs > 1 and alive_count == 1:
        for pid in range(num_programs):
            if alive[pid] == 1:
                winner = pid
                break
    return winner, cycles_run


@numba.njit(cache=True)
def run_battle_kernel(
    prog_instrs: np.ndarray,
    prog_offsets: np.ndarray,
    prog_lengths: np.ndarray,
    start_addrs: np.ndarray,
    core_size: int,
    max_processes: int,
    max_cycles: int,
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    n = core_size
    num_programs = prog_lengths.shape[0]

    core = np.zeros((n, 5), dtype=np.int32)
    owner = np.full(n, -1, dtype=np.int32)

    queues = np.empty((num_programs, max_processes), dtype=np.int32)
    q_head = np.zeros(num_programs, dtype=np.int32)
    q_tail = np.zeros(num_programs, dtype=np.int32)
    q_len = np.zeros(num_programs, dtype=np.int32)
    alive = np.ones(num_programs, dtype=np.uint8)
    survival = np.zeros(num_programs, dtype=np.int32)

    for pid in range(num_programs):
        base = start_addrs[pid] % n
        off = prog_offsets[pid]
        length = prog_lengths[pid]
        for j in range(length):
            addr = (base + j) % n
            core[addr, 0] = prog_instrs[off + j, 0]
            core[addr, 1] = prog_instrs[off + j, 1]
            core[addr, 2] = prog_instrs[off + j, 2] % n
            core[addr, 3] = prog_instrs[off + j, 3]
            core[addr, 4] = prog_instrs[off + j, 4] % n
            owner[addr] = pid
        queues[pid, 0] = base
        q_tail[pid] = 1 % max_processes
        q_len[pid] = 1

    winner, cycles_run = _run_battle_in_buffers(
        core,
        owner,
        queues,
        q_head,
        q_tail,
        q_len,
        alive,
        survival,
        num_programs,
        n,
        max_processes,
        max_cycles,
    )

    territory = np.zeros(num_programs, dtype=np.int32)
    for addr in range(n):
        ow = owner[addr]
        if ow >= 0:
            territory[ow] += 1

    return winner, cycles_run, survival, territory, alive


@numba.njit(cache=True)
def evaluate_pair_batch_kernel(
    instrs_a: np.ndarray,
    offsets_a: np.ndarray,
    lengths_a: np.ndarray,
    instrs_b: np.ndarray,
    offsets_b: np.ndarray,
    lengths_b: np.ndarray,
    pair_a: np.ndarray,
    pair_b: np.ndarray,
    start_a: np.ndarray,
    start_b: np.ndarray,
    core_size: int,
    max_processes: int,
    max_cycles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run M 1v1 battles reusing core and queue buffers across pairings."""
    m = pair_a.shape[0]
    n = core_size

    core = np.zeros((n, 5), dtype=np.int32)
    owner = np.full(n, -1, dtype=np.int32)
    queues = np.empty((2, max_processes), dtype=np.int32)
    q_head = np.zeros(2, dtype=np.int32)
    q_tail = np.zeros(2, dtype=np.int32)
    q_len = np.zeros(2, dtype=np.int32)
    alive = np.ones(2, dtype=np.uint8)
    survival_buf = np.zeros(2, dtype=np.int32)

    winners = np.empty(m, dtype=np.int32)
    cycles_arr = np.empty(m, dtype=np.int32)
    survival_out = np.empty((m, 2), dtype=np.int32)

    for k in range(m):
        core.fill(0)
        owner.fill(-1)
        q_head[0] = 0
        q_head[1] = 0
        q_tail[0] = 1 % max_processes
        q_tail[1] = 1 % max_processes
        q_len[0] = 1
        q_len[1] = 1
        alive[0] = 1
        alive[1] = 1
        survival_buf[0] = 0
        survival_buf[1] = 0

        ia = pair_a[k]
        ib = pair_b[k]
        ba = start_a[k] % n
        bb = start_b[k] % n

        off_a = offsets_a[ia]
        len_a = lengths_a[ia]
        for j in range(len_a):
            addr = (ba + j) % n
            core[addr, 0] = instrs_a[off_a + j, 0]
            core[addr, 1] = instrs_a[off_a + j, 1]
            core[addr, 2] = instrs_a[off_a + j, 2] % n
            core[addr, 3] = instrs_a[off_a + j, 3]
            core[addr, 4] = instrs_a[off_a + j, 4] % n
            owner[addr] = 0
        queues[0, 0] = ba

        off_b = offsets_b[ib]
        len_b = lengths_b[ib]
        for j in range(len_b):
            addr = (bb + j) % n
            core[addr, 0] = instrs_b[off_b + j, 0]
            core[addr, 1] = instrs_b[off_b + j, 1]
            core[addr, 2] = instrs_b[off_b + j, 2] % n
            core[addr, 3] = instrs_b[off_b + j, 3]
            core[addr, 4] = instrs_b[off_b + j, 4] % n
            owner[addr] = 1
        queues[1, 0] = bb

        w, cyc = _run_battle_in_buffers(
            core,
            owner,
            queues,
            q_head,
            q_tail,
            q_len,
            alive,
            survival_buf,
            2,
            n,
            max_processes,
            max_cycles,
        )
        winners[k] = w
        cycles_arr[k] = cyc
        survival_out[k, 0] = survival_buf[0]
        survival_out[k, 1] = survival_buf[1]

    return winners, cycles_arr, survival_out


def run_battle(
    programs: Sequence[Sequence[Instruction]],
    core_size: int = 8000,
    max_cycles: int = 80_000,
    max_processes: int = 8000,
    start_addrs: Sequence[int] | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    min_gap: int = 0,
    use_numba: bool = True,
) -> BattleResult:
    """Place programs (randomly without overlap unless given) and run a battle."""
    if not programs:
        raise ValueError("Must provide at least one program.")

    if start_addrs is None:
        local_rng = rng if rng is not None else np.random.default_rng(seed)
        starts = place_programs_randomly(
            programs, core_size=core_size, rng=local_rng, min_gap=min_gap
        )
    else:
        if len(start_addrs) != len(programs):
            raise ValueError("start_addrs length must match programs length.")
        starts = [addr % core_size for addr in start_addrs]

    if not use_numba:
        vm = CoreVM(core_size=core_size, max_processes=max_processes)
        for pid, (prog, start) in enumerate(zip(programs, starts, strict=True)):
            vm.load_program(prog, start_addr=start, name=f"P{pid}")
        return vm.run(max_cycles=max_cycles)

    instrs, offsets, lengths = pack_programs(programs, core_size=core_size)
    starts_arr = np.array(starts, dtype=np.int32)
    winner_i, cycles_run, survival, territory, alive = run_battle_kernel(
        instrs,
        offsets,
        lengths,
        starts_arr,
        int(core_size),
        int(max_processes),
        int(max_cycles),
    )
    return BattleResult(
        winner=None if winner_i < 0 else int(winner_i),
        cycles_run=int(cycles_run),
        survival_cycles=tuple(int(x) for x in survival),
        territory=tuple(int(x) for x in territory),
        alive_at_end=tuple(bool(x) for x in alive),
    )
