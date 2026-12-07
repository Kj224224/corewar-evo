**Research Question:** How do environmental conditions (memory size, mutation rate, and static vs. changing opponent environments) affect the diversity and open-endedness of evolving Core War programs—specifically, does the population keep producing novel strategies over time, or does it converge to a single dominant strategy?

---

## Project Scope and VM Simplifications

This repository contains a Core War-style virtual machine, a Redcode-like assembler/disassembler, a Numba battle runner, a generational evolutionary loop with JSON checkpoints, a behavioral novelty probe, and plotting/GIF replay scripts.

Deliberate simplifications relative to ICWS'94 Redcode:
- **11 opcodes**: `DAT` (`0`), `MOV` (`1`), `ADD` (`2`), `SUB` (`3`), `JMP` (`4`), `JMZ` (`5`), `JMN` (`6`), `DJN` (`7`), `SPL` (`8`), `CMP` (`9`, alias `SEQ`), and `SLT` (`10`).
- **3 addressing modes (`#`, `$`, `@`) without instruction modifiers**: `#` (immediate), `$` (PC-relative direct), and `@` (PC-relative indirect through the pointer cell's B-field). `MOV`/`ADD`/`SUB` with immediate A operate on the destination's B-field; direct/indirect `MOV` copies the 5-tuple cell and `ADD`/`SUB` modify both operands.
- **Immediate jump/destination targets**: `#` resolves effective write/jump address to `pc` (so `SPL #k` forks `pc`, acting like `SPL 0`).
- **Signed genomes**: Evolved and assembled programs store signed integer offsets and wrap modulo `core_size` when loaded into a core.

---

## Installation

Requires Python 3.11+ (tested on Python 3.13.4).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run tests (34 tests):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Reproducing Experiments, Numbers, and Figures

1. **Run the 90-run parameter sweep** (2 core sizes × 3 mutation rates × 3 environments × 5 seeds, 60 generations each, configured in [configs/sweep.yaml](configs/sweep.yaml)):

   ```powershell
   .\.venv\Scripts\python.exe run_experiments.py --config configs/sweep.yaml --workers 6
   ```

   This writes [results/sweep_metrics.csv](results/sweep_metrics.csv) (5,400 rows), [results/best_genomes.json](results/best_genomes.json), and [results/sweep_config_used.json](results/sweep_config_used.json).

2. **Generate plots, top-5 evolved assemblies, and battle replay GIF**:

   ```powershell
   .\.venv\Scripts\python.exe analyze_results.py
   ```

   This writes `figures/fitness_curves.png`, `figures/diversity_over_time.png`, `figures/novelty_over_time.png`, `figures/opcode_usage_over_time.png`, `figures/top1_vs_dwarf.gif`, and `results/top5_programs.txt`.

3. **Print the Generation 59 summary table from `results/sweep_metrics.csv`**:

   ```powershell
   @'
   import csv
   from collections import defaultdict
   import numpy as np

   rows = list(csv.DictReader(open("results/sweep_metrics.csv")))
   by_cond = defaultdict(list)
   for r in rows:
       if int(r["generation"]) == 59:
           by_cond[(int(r["core_size"]), float(r["mutation_rate"]), r["environment"])].append(r)

   for (n, mut, env), v in sorted(by_cond.items()):
       bf = [float(x["best_bench_fitness"]) for x in v]
       dv = [float(x["diversity"]) for x in v]
       nv = [float(x["novelty"]) for x in v]
       cb = [float(x["cumulative_behaviors"]) for x in v]
       print(
           f"| {n} | {mut:.2f} | `{env}` | "
           f"{np.mean(bf):.3f} +/- {np.std(bf):.3f} | "
           f"{np.mean(dv):.3f} +/- {np.std(dv):.3f} | "
           f"{np.mean(nv):.3f} +/- {np.std(nv):.3f} | "
           f"{np.mean(cb):.1f} +/- {np.std(cb):.1f} |"
       )
   '@ | .\.venv\Scripts\python.exe -
   ```

4. **Measure battle throughput (Dwarf vs. Imp, `core_size=8000`, `max_cycles=80000`)**:

   ```powershell
   @'
   import time
   import numpy as np
   from corewar import assemble, run_battle

   dwarf = assemble("ADD #4, 3\nMOV 2, @2\nJMP -2\nDAT #0, #0")
   imp = assemble("MOV 0, 1")
   _ = run_battle([dwarf, imp], core_size=8000, max_cycles=80000, seed=0)

   rng = np.random.default_rng(1)
   t0 = time.perf_counter()
   for _ in range(200):
       run_battle([dwarf, imp], core_size=8000, max_cycles=80000, rng=rng)
   dt_nb = time.perf_counter() - t0

   t1 = time.perf_counter()
   for _ in range(5):
       run_battle([dwarf, imp], core_size=8000, max_cycles=80000, rng=rng, use_numba=False)
   dt_py = time.perf_counter() - t1

   print(f"Numba: {200/dt_nb:.1f} battles/sec | Python CoreVM: {5/dt_py:.1f} battles/sec")
   '@ | .\.venv\Scripts\python.exe -
   ```

5. **Replay any matchup to an animated GIF**:

   ```powershell
   .\.venv\Scripts\python.exe replay_battle.py dwarf imp --core-size 400 --max-cycles 600 --output figures/dwarf_vs_imp.gif
   ```

---

## Results (Preliminary 60-Generation Sweep)

All figures and numbers below come from running the commands above (`pop_size=120`, `generations=60`, `max_cycles=16000`, `max_processes=min(1000, core_size)`, 5 seeds per condition).

### Battle Throughput
- Measured on this machine: **431.6 battles/sec** (Numba `run_battle`, 200 battles) vs. **2.4 battles/sec** (Python `CoreVM`, 5 battles).

### Generation 59 Summary (mean +/- std across 5 seeds)

| Core Size | Mut. Rate | Environment | Best Benchmark Fitness | Genotypic Diversity | Novelty Rate (Gen 59) | Cumulative Unique Behaviors |
|---:|---:|---|---:|---:|---:|---:|
| 400 | 0.03 | `changing` | 0.839 +/- 0.019 | 0.837 +/- 0.032 | 0.035 +/- 0.010 | 570.6 +/- 145.1 |
| 400 | 0.03 | `coevolution` | 0.713 +/- 0.030 | 0.915 +/- 0.007 | 0.033 +/- 0.025 | 374.6 +/- 97.3 |
| 400 | 0.03 | `static` | 0.925 +/- 0.037 | 0.817 +/- 0.028 | 0.050 +/- 0.045 | 495.8 +/- 126.7 |
| 400 | 0.10 | `changing` | 0.820 +/- 0.021 | 0.929 +/- 0.022 | 0.062 +/- 0.029 | 650.6 +/- 123.3 |
| 400 | 0.10 | `coevolution` | 0.738 +/- 0.025 | 0.965 +/- 0.004 | 0.048 +/- 0.023 | 489.4 +/- 45.1 |
| 400 | 0.10 | `static` | 0.917 +/- 0.030 | 0.919 +/- 0.020 | 0.058 +/- 0.042 | 721.8 +/- 227.2 |
| 400 | 0.25 | `changing` | 0.823 +/- 0.028 | 0.982 +/- 0.003 | 0.105 +/- 0.019 | 931.6 +/- 99.6 |
| 400 | 0.25 | `coevolution` | 0.742 +/- 0.028 | 0.985 +/- 0.002 | 0.058 +/- 0.031 | 699.6 +/- 67.9 |
| 400 | 0.25 | `static` | 0.904 +/- 0.027 | 0.978 +/- 0.004 | 0.080 +/- 0.047 | 1021.6 +/- 183.1 |
| 8000 | 0.03 | `changing` | 0.814 +/- 0.013 | 0.863 +/- 0.043 | 0.018 +/- 0.011 | 329.2 +/- 52.7 |
| 8000 | 0.03 | `coevolution` | 0.731 +/- 0.055 | 0.928 +/- 0.014 | 0.035 +/- 0.029 | 282.8 +/- 82.0 |
| 8000 | 0.03 | `static` | 0.843 +/- 0.006 | 0.874 +/- 0.029 | 0.013 +/- 0.011 | 321.4 +/- 149.7 |
| 8000 | 0.10 | `changing` | 0.804 +/- 0.003 | 0.951 +/- 0.011 | 0.020 +/- 0.036 | 487.8 +/- 147.0 |
| 8000 | 0.10 | `coevolution` | 0.709 +/- 0.020 | 0.966 +/- 0.006 | 0.032 +/- 0.016 | 292.2 +/- 53.4 |
| 8000 | 0.10 | `static` | 0.840 +/- 0.027 | 0.950 +/- 0.007 | 0.017 +/- 0.012 | 412.8 +/- 116.4 |
| 8000 | 0.25 | `changing` | 0.810 +/- 0.007 | 0.981 +/- 0.004 | 0.047 +/- 0.045 | 653.6 +/- 137.1 |
| 8000 | 0.25 | `coevolution` | 0.738 +/- 0.025 | 0.981 +/- 0.006 | 0.055 +/- 0.031 | 534.0 +/- 82.5 |
| 8000 | 0.25 | `static` | 0.832 +/- 0.029 | 0.981 +/- 0.004 | 0.027 +/- 0.008 | 499.2 +/- 108.3 |

### Figures

![Best Benchmark Fitness Over Generations](figures/fitness_curves.png)
![Genotypic Diversity Over Time](figures/diversity_over_time.png)
![Behavioral Novelty and Cumulative Discovery](figures/novelty_over_time.png)
![Opcode Usage Over Time](figures/opcode_usage_over_time.png)

Top-5 evolved assemblies and per-benchmark W/D/L breakdowns are saved in [results/top5_programs.txt](results/top5_programs.txt) (with annotation placeholders).

---

## Findings and Limitations

- **Convergence vs. open-endedness:** *[Placeholder: interpret the contrast between high genotypic edit distance (0.817–0.985) and decaying behavioral novelty rate (0.013–0.105 at gen 59).]*
- **Core size (`400` vs. `8000`):** *[Placeholder: discuss why `core=400` achieves higher benchmark fitness (up to 0.925 vs. 0.843) and more unique behaviors than `core=8000` within `max_cycles=16000`.]*
- **Environment (`static` vs. `changing` vs. `coevolution`):** *[Placeholder: compare peak benchmark fitness in `static`, behavioral exploration across mutation rates, and why `coevolution` stays around 0.709–0.742 on external benchmarks.]*
- **Dominant evolved motifs (`results/top5_programs.txt`):** *[Placeholder: note the role of `SPL`/`DJN` enrichment and immediate `SPL #k` resolving to `pc` in this simplified VM.]*
- **Methodological limitations:** *[Placeholder: discuss 60-generation horizon, `max_cycles=16000`, coarse 500-cycle `JMP 0` probe signature, and lack of ICWS'94 modifiers / spatial multi-organism soups.]*

---

## Related Work

*All references below are unverified until confirmed by the author.*

- **[Unverified] Core War:** A. K. Dewdney, *"Computer Recreations: In the game called Core War hostile programs engage in a battle of bits"*, *Scientific American* (May 1984).
- **[Unverified] Tierra:** Thomas S. Ray (1991), self-replicating assembly programs competing for CPU time and memory.
- **[Unverified] Avida:** Charles Ofria, Claus O. Wilke, Richard E. Lenski, et al. — digital evolution platform for studying adaptation and complexity.
- **[Unverified] Core War Evolution:** Prior genetic programming and coevolution studies in Redcode.

---

## AI Assistance

Parts of this code were written with AI assistance and reviewed by the author.
