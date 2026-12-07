"""Unit tests for the Redcode-like assembler and disassembler."""

import pytest

from corewar.assembler import AssemblyError, assemble, disassemble
from corewar.isa import Instruction, Mode, Opcode


def test_assemble_imp_and_dwarf() -> None:
    imp = assemble("MOV 0, 1")
    assert imp == [Instruction(Opcode.MOV, Mode.DIRECT, 0, Mode.DIRECT, 1)]

    dwarf_src = """
    ; Classic Dwarf bomber
    loop: ADD #4, 3
          MOV 2, @2
          JMP loop
          DAT #0, #0
    """
    dwarf = assemble(dwarf_src)
    assert dwarf == [
        Instruction(Opcode.ADD, Mode.IMMEDIATE, 4, Mode.DIRECT, 3),
        Instruction(Opcode.MOV, Mode.DIRECT, 2, Mode.INDIRECT, 2),
        Instruction(Opcode.JMP, Mode.DIRECT, -2, Mode.IMMEDIATE, 0),
        Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, Mode.IMMEDIATE, 0),
    ]


def test_assemble_labels_forward_and_redcode_style() -> None:
    src = """
    start   JMZ done, count
            DJN start, count
    done:   DAT 0
    count   DAT #0, #3
    """
    prog = assemble(src)
    assert len(prog) == 4
    assert prog[0] == Instruction(Opcode.JMZ, Mode.DIRECT, 2, Mode.DIRECT, 3)
    assert prog[1] == Instruction(Opcode.DJN, Mode.DIRECT, -1, Mode.DIRECT, 2)
    assert prog[2] == Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, Mode.IMMEDIATE, 0)
    assert prog[3] == Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, Mode.IMMEDIATE, 3)


def test_seq_alias_for_cmp() -> None:
    prog = assemble("seq $1, @2\ncmp #5, 3")
    assert prog[0].opcode == Opcode.CMP
    assert prog[1].opcode == Opcode.CMP


def test_disassemble_roundtrip() -> None:
    src = """
    MOV #5, $10
    ADD @-1, 2
    SUB #1, @3
    JMP -2
    JMZ 4, #0
    JMN -3, 1
    DJN -1, 2
    SPL 1
    CMP 0, 1
    SLT #2, 5
    DAT #0, #0
    """
    prog = assemble(src)
    text = disassemble(prog)
    assert assemble(text) == prog

    # Also verify wraparound formatting when core_size is given
    wrapped = [inst.normalize(100) for inst in prog]
    text_wrapped = disassemble(wrapped, core_size=100)
    assert "JMP -2" in text_wrapped
    assert assemble(text_wrapped) == prog


@pytest.mark.parametrize(
    "bad_src",
    [
        "FOO 1, 2",
        "MOV 1",
        "MOV 1, 2, 3",
        "JMP",
        "MOV #, 1",
        "JMP unknown_label",
        "dup: NOP\ndup: DAT 0",
    ],
)
def test_assemble_errors(bad_src: str) -> None:
    with pytest.raises(AssemblyError):
        assemble(bad_src)
