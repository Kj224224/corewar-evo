"""Instruction set architecture definitions for the Core War VM."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple


class Opcode(IntEnum):
    """Supported VM opcodes.

    DAT is assigned 0 so a zero-initialized core cell (0, 0, 0, 0, 0)
    corresponds to ``DAT #0, #0``.
    """

    DAT = 0
    MOV = 1
    ADD = 2
    SUB = 3
    JMP = 4
    JMZ = 5
    JMN = 6
    DJN = 7
    SPL = 8
    CMP = 9
    SLT = 10


class Mode(IntEnum):
    IMMEDIATE = 0  # '#': literal value; effective write/jump address is PC
    DIRECT = 1  # '$': PC-relative offset
    INDIRECT = 2  # '@': PC-relative pointer whose B-field gives secondary offset


OPCODE_NAMES: dict[Opcode, str] = {op: op.name for op in Opcode}
NAME_TO_OPCODE: dict[str, Opcode] = {op.name: op for op in Opcode}
NAME_TO_OPCODE["SEQ"] = Opcode.CMP

MODE_SYMBOLS: dict[Mode, str] = {
    Mode.IMMEDIATE: "#",
    Mode.DIRECT: "$",
    Mode.INDIRECT: "@",
}
SYMBOL_TO_MODE: dict[str, Mode] = {sym: mode for mode, sym in MODE_SYMBOLS.items()}

# Column indices for NumPy core representation (shape: (core_size, 5))
COL_OPCODE = 0
COL_MODE_A = 1
COL_OP_A = 2
COL_MODE_B = 3
COL_OP_B = 4


class Instruction(NamedTuple):
    """Redcode-like instruction; operands stay signed until wrapped modulo core_size."""

    opcode: Opcode
    mode_a: Mode = Mode.DIRECT
    op_a: int = 0
    mode_b: Mode = Mode.DIRECT
    op_b: int = 0

    def normalize(self, core_size: int) -> Instruction:
        return Instruction(
            opcode=Opcode(self.opcode),
            mode_a=Mode(self.mode_a),
            op_a=self.op_a % core_size,
            mode_b=Mode(self.mode_b),
            op_b=self.op_b % core_size,
        )

    def to_tuple(self, core_size: int | None = None) -> tuple[int, int, int, int, int]:
        a = self.op_a % core_size if core_size is not None else int(self.op_a)
        b = self.op_b % core_size if core_size is not None else int(self.op_b)
        return (int(self.opcode), int(self.mode_a), a, int(self.mode_b), b)

    @classmethod
    def from_tuple(
        cls,
        row: tuple[int, int, int, int, int] | list[int],
    ) -> Instruction:
        return cls(
            opcode=Opcode(int(row[0])),
            mode_a=Mode(int(row[1])),
            op_a=int(row[2]),
            mode_b=Mode(int(row[3])),
            op_b=int(row[4]),
        )
