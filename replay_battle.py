"""CLI tool to replay any Redcode battle and save it as an animated GIF."""

from __future__ import annotations

import argparse
from pathlib import Path

from corewar.analysis import render_battle_gif
from corewar.assembler import assemble
from corewar.benchmarks import get_benchmarks
from corewar.isa import Instruction


def _load_warrior(spec: str) -> list[Instruction]:
    benchmarks = get_benchmarks()
    if spec in benchmarks:
        return benchmarks[spec]
    path = Path(spec)
    if path.exists():
        return assemble(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Warrior {spec!r} is neither a file nor a known benchmark ({list(benchmarks)})."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a Core War battle and render the core as an animated GIF."
    )
    parser.add_argument(
        "warriors",
        nargs="+",
        help="Benchmark names (imp, dwarf, stone, scanner, imp_ring, imp_dwarf) or file paths.",
    )
    parser.add_argument("--output", type=Path, default=Path("figures/battle_replay.gif"))
    parser.add_argument("--core-size", type=int, default=400)
    parser.add_argument("--max-cycles", type=int, default=600)
    parser.add_argument("--max-processes", type=int, default=200)
    parser.add_argument("--sample-every", type=int, default=4)
    parser.add_argument("--duration-ms", type=int, default=70)
    parser.add_argument("--scale", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    progs = [_load_warrior(w) for w in args.warriors]
    res, out = render_battle_gif(
        progs,
        output_path=args.output,
        core_size=args.core_size,
        max_cycles=args.max_cycles,
        max_processes=args.max_processes,
        seed=args.seed,
        sample_every=args.sample_every,
        duration_ms=args.duration_ms,
        scale=args.scale,
    )
    print(
        f"Rendered {out}: winner={res.winner}, cycles={res.cycles_run}, "
        f"survival={res.survival_cycles}, territory={res.territory}"
    )


if __name__ == "__main__":
    main()
