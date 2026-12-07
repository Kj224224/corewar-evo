"""Behavioral signatures and novelty tracking via standard probe battles."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence

import numba
import numpy as np

from corewar.battle import _run_battle_in_buffers, pack_programs
from corewar.isa import Instruction, Mode, Opcode

_OP_JMP = int(Opcode.JMP)
_MODE_DIR = int(Mode.DIRECT)
_MODE_IMM = int(Mode.IMMEDIATE)


@numba.njit(cache=True)
def _probe_behaviors_kernel(
    instrs: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    core_size: int,
    max_processes: int,
    probe_cycles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_programs = lengths.shape[0]
    n = core_size
    opp_start = n // 2

    core = np.zeros((n, 5), dtype=np.int32)
    owner = np.full(n, -1, dtype=np.int32)
    queues = np.empty((2, max_processes), dtype=np.int32)
    q_head = np.zeros(2, dtype=np.int32)
    q_tail = np.zeros(2, dtype=np.int32)
    q_len = np.zeros(2, dtype=np.int32)
    alive = np.ones(2, dtype=np.uint8)
    survival_buf = np.zeros(2, dtype=np.int32)

    write_masks = np.zeros(num_programs, dtype=np.uint32)
    write_counts = np.zeros(num_programs, dtype=np.int32)
    survivals = np.zeros(num_programs, dtype=np.int32)
    end_procs = np.zeros(num_programs, dtype=np.int32)
    outcomes = np.zeros(num_programs, dtype=np.int32)

    for idx in range(num_programs):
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

        off = offsets[idx]
        length = lengths[idx]
        for j in range(length):
            addr = j % n
            core[addr, 0] = instrs[off + j, 0]
            core[addr, 1] = instrs[off + j, 1]
            core[addr, 2] = instrs[off + j, 2] % n
            core[addr, 3] = instrs[off + j, 3]
            core[addr, 4] = instrs[off + j, 4] % n
            owner[addr] = 0
        queues[0, 0] = 0

        # Standard passive sentinel: JMP 0 at opp_start
        core[opp_start, 0] = _OP_JMP
        core[opp_start, 1] = _MODE_DIR
        core[opp_start, 2] = 0
        core[opp_start, 3] = _MODE_IMM
        core[opp_start, 4] = 0
        owner[opp_start] = 1
        queues[1, 0] = opp_start

        winner, _ = _run_battle_in_buffers(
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
            probe_cycles,
        )

        # Exclude initial loaded body [0, length) so stationary programs record 0 writes.
        mask = np.uint32(0)
        write_count = 0
        for addr in range(n):
            if owner[addr] == 0 and addr >= length:
                write_count += 1
                bin_idx = (addr * 32) // n
                mask |= np.uint32(1) << np.uint32(bin_idx)

        write_masks[idx] = mask
        write_counts[idx] = write_count
        survivals[idx] = survival_buf[0]
        end_procs[idx] = q_len[0] if alive[0] == 1 else 0
        outcomes[idx] = winner

    return write_masks, write_counts, survivals, end_procs, outcomes


BehaviorSignature = tuple[int, int, int, int, int]


def compute_behavior_signatures(
    programs: Sequence[Sequence[Instruction]],
    core_size: int = 800,
    max_processes: int = 400,
    probe_cycles: int = 500,
) -> list[BehaviorSignature]:
    """Compute quantized behavioral signatures for a batch of programs.

    Each signature is ``(write_mask_32, write_bucket, surv_bucket, proc_bucket, outcome)``
    obtained from a deterministic probe battle against a passive ``JMP 0`` sentinel.
    """
    if not programs:
        return []

    instrs, offsets, lengths = pack_programs(programs, core_size=core_size)
    masks, wcounts, survs, procs, outcomes = _probe_behaviors_kernel(
        instrs,
        offsets,
        lengths,
        int(core_size),
        int(max_processes),
        int(probe_cycles),
    )

    write_bins = (1, 2, 5, 17, 65)
    surv_bins = (1, probe_cycles // 2, probe_cycles)
    proc_bins = (1, 2, 5)

    signatures: list[BehaviorSignature] = []
    for i in range(len(programs)):
        w_bucket = bisect_right(write_bins, int(wcounts[i]))
        s_bucket = bisect_right(surv_bins, int(survs[i]))
        p_bucket = bisect_right(proc_bins, int(procs[i]))
        signatures.append((int(masks[i]), w_bucket, s_bucket, p_bucket, int(outcomes[i])))

    return signatures


class NoveltyTracker:
    def __init__(self) -> None:
        self.seen: set[BehaviorSignature] = set()

    def update(self, signatures: Sequence[BehaviorSignature]) -> tuple[float, int, int]:
        """Return ``(novelty_fraction, unique_in_batch, cumulative_seen)`` and update archive."""
        if not signatures:
            return 0.0, 0, len(self.seen)

        novel_count = sum(1 for sig in signatures if sig not in self.seen)
        unique_in_batch = len(set(signatures))
        self.seen.update(signatures)
        return novel_count / len(signatures), unique_in_batch, len(self.seen)
