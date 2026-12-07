"""Unit tests for Stage 1 CoreVM instruction semantics and classic battles."""

from corewar.assembler import assemble
from corewar.isa import Instruction, Mode, Opcode
from corewar.vm import CoreVM


def test_dat_kills_process() -> None:
    vm = CoreVM(core_size=20)
    vm.load_program(assemble("DAT #0, #0"), start_addr=0)
    res = vm.run(max_cycles=10)
    assert res.alive_at_end == (False,)
    assert res.survival_cycles == (0,)
    assert res.cycles_run == 1


def test_mov_immediate_direct_and_indirect() -> None:
    vm = CoreVM(core_size=20)
    src = """
    MOV #7, 4       ; sets B-field of cell 4 to 7
    MOV 3, @3       ; copies cell 4 (DAT #0, #7) to cell (4 + 7) = 11
    MOV $0, $10     ; copies self to cell 12
    DAT #0, #0
    DAT #0, #0
    """
    vm.load_program(assemble(src), start_addr=0)
    vm.step_program(0)  # MOV #7, 4
    assert vm.read_instruction(4) == Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, Mode.IMMEDIATE, 7)

    vm.step_program(0)  # MOV 3, @3
    assert vm.read_instruction(11) == Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, Mode.IMMEDIATE, 7)

    vm.step_program(0)  # MOV $0, $10
    assert vm.read_instruction(12) == Instruction(Opcode.MOV, Mode.DIRECT, 0, Mode.DIRECT, 10)


def test_add_and_sub_immediate_and_direct() -> None:
    vm = CoreVM(core_size=10)
    src = """
    ADD #3, 4       ; cell 4 op_b becomes (2 + 3) % 10 = 5
    SUB #7, 3       ; cell 4 op_b becomes (5 - 7) % 10 = 8 (wraparound)
    ADD 3, 2        ; adds cell 5 (1, 2) to cell 4 (1, 8) -> (2, 0)
    SUB 2, 1        ; subs cell 5 (1, 2) from cell 4 (2, 0) -> (1, 8)
    DAT #1, #2
    DAT #1, #2
    """
    vm.load_program(assemble(src), start_addr=0)
    vm.step_program(0)
    assert vm.read_instruction(4).op_b == 5
    vm.step_program(0)
    assert vm.read_instruction(4).op_b == 8
    vm.step_program(0)
    assert vm.read_instruction(4).op_a == 2
    assert vm.read_instruction(4).op_b == 0
    vm.step_program(0)
    assert vm.read_instruction(4).op_a == 1
    assert vm.read_instruction(4).op_b == 8


def test_jmp_and_negative_wraparound() -> None:
    vm = CoreVM(core_size=16)
    vm.load_program(assemble("JMP -2"), start_addr=0)
    vm.step_program(0)
    assert list(vm.programs[0].processes) == [14]


def test_jmz_jmn_djn() -> None:
    vm = CoreVM(core_size=20)
    src = """
    JMZ 2, 5        ; cell 5 has op_b=0 -> jumps to pc+2 = 2
    DAT #0, #0
    JMN 2, 4        ; cell 6 has op_b=2 -> jumps to pc+2 = 4
    DAT #0, #0
    DJN 0, 2        ; decrements cell 6 op_b (2->1 != 0) -> loops at pc=4
    DAT #0, #0
    DAT #0, #2
    """
    vm.load_program(assemble(src), start_addr=0)
    vm.step_program(0)
    assert list(vm.programs[0].processes) == [2]
    vm.step_program(0)
    assert list(vm.programs[0].processes) == [4]
    vm.step_program(0)  # DJN: 2 -> 1, loops to 4
    assert vm.read_instruction(6).op_b == 1
    assert list(vm.programs[0].processes) == [4]
    vm.step_program(0)  # DJN: 1 -> 0, falls through to 5 (DAT)
    assert vm.read_instruction(6).op_b == 0
    assert list(vm.programs[0].processes) == [5]
    vm.step_program(0)  # executes DAT at 5 -> dies
    assert not vm.programs[0].alive


def test_cmp_and_slt() -> None:
    vm = CoreVM(core_size=20)
    src = """
    CMP 4, 5        ; cell 4 == cell 5 -> skips next (pc -> 2)
    DAT #0, #0
    SLT #1, 3       ; 1 < 5 -> skips next (pc -> 4)
    DAT #0, #0
    DAT #0, #5
    DAT #0, #5
    """
    vm.load_program(assemble(src), start_addr=0)
    vm.step_program(0)
    assert list(vm.programs[0].processes) == [2]
    vm.step_program(0)
    assert list(vm.programs[0].processes) == [4]

    # Non-skip cases
    vm2 = CoreVM(core_size=20)
    src2 = """
    CMP 4, 5        ; cell 4 != cell 5 -> goes to pc+1 = 1
    SLT #9, 3       ; 9 < 4 is False -> goes to pc+1 = 2
    DAT #0, #0
    DAT #0, #0
    DAT #0, #4
    DAT #0, #5
    """
    vm2.load_program(assemble(src2), start_addr=0)
    vm2.step_program(0)
    assert list(vm2.programs[0].processes) == [1]
    vm2.step_program(0)
    assert list(vm2.programs[0].processes) == [2]


def test_spl_order_and_process_cap() -> None:
    vm = CoreVM(core_size=20, max_processes=3)
    src = """
    SPL 2
    JMP 0
    JMP 0
    """
    vm.load_program(assemble(src), start_addr=0)
    # Initial process at 0 executes SPL 2 -> enqueues 1, then 2
    vm.step_program(0)
    assert list(vm.programs[0].processes) == [1, 2]

    # Replace cell 1 with another SPL to hit the cap of 3
    vm2 = CoreVM(core_size=20, max_processes=3)
    src2 = """
    SPL 0
    JMP 0
    """
    vm2.load_program(assemble(src2), start_addr=0)
    vm2.step_program(0)  # queue: [1, 0] (len 2)
    assert len(vm2.programs[0].processes) == 2
    vm2.step_program(0)  # pc=1 (JMP 0) -> queue: [0, 0] (len 2)
    vm2.step_program(0)  # pc=0 (SPL 0) -> enqueues 1, then 0 (len 3 == cap)
    assert len(vm2.programs[0].processes) == 3
    vm2.step_program(0)  # pc=0 (SPL 0) -> pops 0 (len 2), appends 1 (len 3 == cap), drops fork
    assert len(vm2.programs[0].processes) == 3


def test_imp_wraparound_and_survival() -> None:
    core_size = 50
    vm = CoreVM(core_size=core_size)
    imp = assemble("MOV 0, 1")
    vm.load_program(imp, start_addr=48, name="Imp")
    res = vm.run(max_cycles=10)
    assert res.alive_at_end == (True,)
    assert res.survival_cycles == (10,)
    # Started at 48, ran 10 cycles -> copied across 49, 0, ..., 8
    assert list(vm.programs[0].processes) == [(48 + 10) % core_size]
    assert vm.read_instruction(0) == imp[0].normalize(core_size)


def test_dwarf_defeats_stationary_warrior() -> None:
    dwarf = assemble(
        """
        ADD #4, 3
        MOV 2, @2
        JMP -2
        DAT #0, #0
        """
    )
    sitting_duck = assemble("JMP 0")

    vm = CoreVM(core_size=100)
    vm.load_program(dwarf, start_addr=0, name="Dwarf")
    # Dwarf bombs 3 + 4*k = 7, 11, 15, ..., 39, ..., so place Duck at 39
    vm.load_program(sitting_duck, start_addr=39, name="Duck")

    res = vm.run(max_cycles=500)
    assert res.winner == 0
    assert res.alive_at_end == (True, False)
    assert res.territory[0] > res.territory[1]


def test_dwarf_vs_imp_battle() -> None:
    dwarf = assemble(
        """
        ADD #4, 3
        MOV 2, @2
        JMP -2
        DAT #0, #0
        """
    )
    imp = assemble("MOV 0, 1")

    # Imp placed at 100 in core 200: Imp moves 100..199->0 and overwrites Dwarf -> draw
    vm_draw = CoreVM(core_size=200)
    vm_draw.load_program(dwarf, start_addr=0, name="Dwarf")
    vm_draw.load_program(imp, start_addr=100, name="Imp")
    res_draw = vm_draw.run(max_cycles=2000)
    assert res_draw.winner is None
    assert res_draw.alive_at_end == (True, True)

    # Cycle 0: Dwarf executes ADD; Imp at 6 copies MOV to 7 and sets next PC = 7.
    # Cycle 1: Dwarf executes MOV 2, @2, bombing cell 7 with DAT right before Imp runs at 7!
    vm_win = CoreVM(core_size=200)
    vm_win.load_program(dwarf, start_addr=0, name="Dwarf")
    vm_win.load_program(imp, start_addr=6, name="Imp")
    res_win = vm_win.run(max_cycles=20)
    assert res_win.winner == 0
    assert res_win.alive_at_end == (True, False)
