"""Unit tests for Stage 3 evolutionary operators, fitness evaluation, and checkpointing."""

from pathlib import Path

import numpy as np

from corewar.battle import evaluate_pair_batch_kernel, pack_programs, run_battle
from corewar.evolution import (
    EvolutionConfig,
    load_checkpoint,
    mutate_delete,
    mutate_genome,
    mutate_insert,
    mutate_mode,
    mutate_opcode,
    mutate_operand,
    normalized_edit_distance,
    one_point_crossover,
    population_diversity,
    random_genome,
    run_evolution,
)
from corewar.isa import Instruction, Mode, Opcode


def test_mutation_operators_and_bounds() -> None:
    rng = np.random.default_rng(7)
    inst = Instruction(Opcode.MOV, Mode.DIRECT, 0, Mode.DIRECT, 1)

    m_op = mutate_opcode(inst, rng)
    assert m_op.opcode != inst.opcode
    assert m_op[1:] == inst[1:]

    m_mode = mutate_mode(inst, rng)
    assert (m_mode.mode_a != inst.mode_a) or (m_mode.mode_b != inst.mode_b)

    m_val = mutate_operand(inst, rng, core_size=200)
    assert (m_val.op_a != inst.op_a) or (m_val.op_b != inst.op_b)

    # Regression: mutate_operand must mutate one field in place, never copy op_a <-> op_b.
    asym = Instruction(Opcode.MOV, Mode.DIRECT, 100, Mode.DIRECT, -100)
    for _ in range(100):
        mutated = mutate_operand(asym, rng, core_size=1000, perturb_std=5.0)
        changed_a = mutated.op_a != asym.op_a
        changed_b = mutated.op_b != asym.op_b
        assert changed_a != changed_b
        if changed_a:
            assert mutated.op_b == asym.op_b
        else:
            assert mutated.op_a == asym.op_a

    genome = random_genome(rng, min_len=3, max_len=5, core_size=200)
    inserted = mutate_insert(genome, rng, max_len=10, core_size=200)
    assert len(inserted) == len(genome) + 1
    capped = mutate_insert([inst] * 5, rng, max_len=5, core_size=200)
    assert len(capped) == 5

    deleted = mutate_delete(genome, rng)
    assert len(deleted) == len(genome) - 1
    singleton = mutate_delete([inst], rng)
    assert len(singleton) == 1

    for _ in range(20):
        genome = mutate_genome(genome, rng, mutation_rate=0.5, max_len=12, core_size=200)
        assert 1 <= len(genome) <= 12


def test_one_point_crossover() -> None:
    rng = np.random.default_rng(11)
    p1 = random_genome(rng, 5, 8, core_size=200)
    p2 = random_genome(rng, 5, 8, core_size=200)
    for _ in range(20):
        c1, c2 = one_point_crossover(p1, p2, rng, max_len=10)
        assert 1 <= len(c1) <= 10
        assert 1 <= len(c2) <= 10


def test_normalized_edit_distance_and_diversity() -> None:
    a = [
        Instruction(Opcode.MOV, Mode.DIRECT, 0, Mode.DIRECT, 1),
        Instruction(Opcode.JMP, Mode.DIRECT, -2, Mode.IMMEDIATE, 0),
    ]
    a_wrapped = [
        Instruction(Opcode.MOV, Mode.DIRECT, 0, Mode.DIRECT, 1),
        Instruction(Opcode.JMP, Mode.DIRECT, 98, Mode.IMMEDIATE, 0),
    ]
    b = [
        Instruction(Opcode.ADD, Mode.IMMEDIATE, 4, Mode.DIRECT, 3),
        Instruction(Opcode.DAT, Mode.IMMEDIATE, 0, Mode.IMMEDIATE, 0),
    ]
    assert normalized_edit_distance(a, a) == 0.0
    assert normalized_edit_distance(a, a_wrapped, core_size=100) == 0.0
    assert normalized_edit_distance(a, b) == 1.0

    rng = np.random.default_rng(0)
    assert population_diversity([a, a, a], rng, sample_size=3, core_size=100) == 0.0
    assert population_diversity([a, b], rng, sample_size=2, core_size=100) == 1.0


def test_batch_kernel_matches_run_battle() -> None:
    rng = np.random.default_rng(99)
    pop = [random_genome(rng, 3, 10, core_size=200) for _ in range(6)]
    instrs, offsets, lengths = pack_programs(pop, core_size=200)
    pair_a = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    pair_b = np.array([1, 2, 3, 4, 5, 0], dtype=np.int32)
    start_a = np.array([0, 20, 40, 60, 80, 100], dtype=np.int32)
    start_b = np.array([100, 120, 140, 160, 180, 10], dtype=np.int32)

    winners, cycles, surv = evaluate_pair_batch_kernel(
        instrs,
        offsets,
        lengths,
        instrs,
        offsets,
        lengths,
        pair_a,
        pair_b,
        start_a,
        start_b,
        200,
        64,
        500,
    )

    for k in range(len(pair_a)):
        res = run_battle(
            [pop[pair_a[k]], pop[pair_b[k]]],
            core_size=200,
            max_cycles=500,
            max_processes=64,
            start_addrs=[int(start_a[k]), int(start_b[k])],
        )
        expected_w = -1 if res.winner is None else res.winner
        assert int(winners[k]) == expected_w
        assert int(cycles[k]) == res.cycles_run
        assert (int(surv[k, 0]), int(surv[k, 1])) == res.survival_cycles


def test_evolution_modes_and_exact_checkpoint_resume(tmp_path: Path) -> None:
    for mode in ("coevolution", "fixed", "rotating"):
        cfg = EvolutionConfig(
            pop_size=16,
            generations=4,
            max_len=15,
            init_min_len=3,
            init_max_len=8,
            core_size=200,
            max_cycles=400,
            max_processes=32,
            opponents_per_eval=3,
            opponent_mode=mode,
            rotation_period=2,
            diversity_sample_size=8,
            seed=123,
        )
        state = run_evolution(cfg)
        assert len(state.history) == 4
        assert state.generation == 4
        assert 1 <= len(state.best_genome) <= 15
        for stats in state.history:
            assert 0.0 <= stats.diversity <= 1.0
            assert sum(stats.opcode_counts.values()) > 0

    # Bit-identical checkpoint & resume test
    ckpt_dir = tmp_path / "ckpts"
    full_cfg = EvolutionConfig(
        pop_size=20,
        generations=6,
        max_len=15,
        init_min_len=3,
        init_max_len=8,
        core_size=200,
        max_cycles=400,
        max_processes=32,
        opponents_per_eval=3,
        opponent_mode="coevolution",
        checkpoint_every=3,
        checkpoint_dir=str(ckpt_dir),
        seed=777,
    )
    full_state = run_evolution(full_cfg)
    repeat_state = run_evolution(full_cfg)
    assert repeat_state.population == full_state.population
    assert repeat_state.history == full_state.history

    ckpt_3 = ckpt_dir / "checkpoint_gen_0003.json"
    assert ckpt_3.exists()

    resumed_state = run_evolution(state=load_checkpoint(ckpt_3))
    assert resumed_state.generation == full_state.generation
    assert resumed_state.best_fitness == full_state.best_fitness
    assert resumed_state.best_genome == full_state.best_genome
    assert resumed_state.population == full_state.population
    assert resumed_state.history == full_state.history
