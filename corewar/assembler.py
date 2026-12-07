"""Simple Redcode-like assembler and disassembler."""

from __future__ import annotations

import re
from collections.abc import Sequence

from corewar.isa import (
    MODE_SYMBOLS,
    NAME_TO_OPCODE,
    OPCODE_NAMES,
    SYMBOL_TO_MODE,
    Instruction,
    Mode,
    Opcode,
)

_LABEL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class AssemblyError(ValueError):
    pass


def _parse_operand(
    token: str,
    current_idx: int,
    labels: dict[str, int],
    default_mode: Mode,
) -> tuple[Mode, int]:
    mode = default_mode
    expr = token
    if token[0] in SYMBOL_TO_MODE:
        mode = SYMBOL_TO_MODE[token[0]]
        expr = token[1:]
        if not expr:
            raise AssemblyError(f"Missing operand value after mode '{token[0]}'.")

    key = expr.lower()
    if key in labels:
        return mode, labels[key] - current_idx

    try:
        value = int(expr, 10)
    except ValueError as exc:
        raise AssemblyError(f"Invalid operand or unknown label: {token!r}") from exc

    return mode, value


def assemble(source: str) -> list[Instruction]:
    """Assemble Redcode-like source into instructions.

    Supports ``;`` comments, ``label:`` or ``label OPCODE`` labels, ``#``/``$``/``@`` modes,
    0-2 operand ``DAT`` (omitted modes default to ``#``), and 1-2 operand ``JMP``/``SPL``.
    """
    parsed_lines: list[tuple[int, str, list[str]]] = []
    labels: dict[str, int] = {}

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        clean = raw_line.split(";", 1)[0].strip()
        if not clean:
            continue

        tokens = clean.replace(",", " ").split()
        if not tokens:
            continue

        while tokens and tokens[0].endswith(":"):
            label = tokens[0][:-1]
            if not _LABEL_RE.match(label):
                raise AssemblyError(f"Line {line_no}: invalid label {label!r}")
            key = label.lower()
            if key in labels:
                raise AssemblyError(f"Line {line_no}: duplicate label {label!r}")
            labels[key] = len(parsed_lines)
            tokens = tokens[1:]

        if not tokens:
            continue

        # Also accept Redcode-style labels without a trailing colon.
        head_upper = tokens[0].upper()
        if head_upper not in NAME_TO_OPCODE and _LABEL_RE.match(tokens[0]):
            if len(tokens) < 2 or tokens[1].upper() not in NAME_TO_OPCODE:
                raise AssemblyError(
                    f"Line {line_no}: unknown opcode or malformed label {tokens[0]!r}"
                )
            key = tokens[0].lower()
            if key in labels:
                raise AssemblyError(f"Line {line_no}: duplicate label {tokens[0]!r}")
            labels[key] = len(parsed_lines)
            tokens = tokens[1:]
            head_upper = tokens[0].upper()

        if head_upper not in NAME_TO_OPCODE:
            raise AssemblyError(f"Line {line_no}: unknown opcode {tokens[0]!r}")

        parsed_lines.append((line_no, head_upper, tokens[1:]))

    instructions: list[Instruction] = []
    for idx, (line_no, op_name, operands) in enumerate(parsed_lines):
        opcode = NAME_TO_OPCODE[op_name]
        try:
            inst = _build_instruction(opcode, operands, idx, labels)
        except AssemblyError as exc:
            raise AssemblyError(f"Line {line_no}: {exc}") from exc
        instructions.append(inst)

    return instructions


def _build_instruction(
    opcode: Opcode,
    operands: list[str],
    idx: int,
    labels: dict[str, int],
) -> Instruction:
    if opcode == Opcode.DAT:
        if len(operands) == 0:
            return Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, Mode.IMMEDIATE, 0)
        if len(operands) == 1:
            mode_b, op_b = _parse_operand(operands[0], idx, labels, Mode.IMMEDIATE)
            return Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, mode_b, op_b)
        if len(operands) == 2:
            mode_a, op_a = _parse_operand(operands[0], idx, labels, Mode.IMMEDIATE)
            mode_b, op_b = _parse_operand(operands[1], idx, labels, Mode.IMMEDIATE)
            return Instruction(Opcode.DAT, mode_a, op_a, mode_b, op_b)
        raise AssemblyError(f"DAT takes 0-2 operands, got {len(operands)}")

    if opcode in (Opcode.JMP, Opcode.SPL):
        if len(operands) == 1:
            mode_a, op_a = _parse_operand(operands[0], idx, labels, Mode.DIRECT)
            return Instruction(opcode, mode_a, op_a, Mode.IMMEDIATE, 0)
        if len(operands) == 2:
            mode_a, op_a = _parse_operand(operands[0], idx, labels, Mode.DIRECT)
            mode_b, op_b = _parse_operand(operands[1], idx, labels, Mode.DIRECT)
            return Instruction(opcode, mode_a, op_a, mode_b, op_b)
        raise AssemblyError(f"{opcode.name} takes 1-2 operands, got {len(operands)}")

    if len(operands) != 2:
        raise AssemblyError(f"{opcode.name} requires 2 operands, got {len(operands)}")

    mode_a, op_a = _parse_operand(operands[0], idx, labels, Mode.DIRECT)
    mode_b, op_b = _parse_operand(operands[1], idx, labels, Mode.DIRECT)
    return Instruction(opcode, mode_a, op_a, mode_b, op_b)


def _format_signed_offset(value: int, core_size: int | None) -> int:
    # Map wrapped offsets in the upper half of the core back to negative values.
    if core_size is not None:
        value = value % core_size
        if value > core_size // 2:
            value -= core_size
    return value


def _format_operand(mode: Mode, value: int, core_size: int | None) -> str:
    signed_val = _format_signed_offset(value, core_size)
    if mode == Mode.DIRECT:
        return str(signed_val)
    return f"{MODE_SYMBOLS[mode]}{signed_val}"


def disassemble(
    instructions: Sequence[Instruction],
    core_size: int | None = None,
) -> str:
    lines: list[str] = []
    for inst in instructions:
        op_str = OPCODE_NAMES[Opcode(inst.opcode)]
        a_str = _format_operand(Mode(inst.mode_a), inst.op_a, core_size)
        b_str = _format_operand(Mode(inst.mode_b), inst.op_b, core_size)
        lines.append(f"{op_str} {a_str}, {b_str}")
    return "\n".join(lines)
