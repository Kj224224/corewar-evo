"""Core War-style evolvable virtual machine research package."""

from corewar.assembler import assemble, disassemble
from corewar.battle import place_programs_randomly, run_battle
from corewar.isa import Instruction, Mode, Opcode
from corewar.vm import BattleResult, CoreVM, ProgramState

__all__ = [
    "BattleResult",
    "CoreVM",
    "Instruction",
    "Mode",
    "Opcode",
    "ProgramState",
    "assemble",
    "disassemble",
    "place_programs_randomly",
    "run_battle",
]
