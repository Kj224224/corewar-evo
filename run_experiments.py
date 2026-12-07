"""CLI entry point for running reproducible Core War evolution sweeps."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from corewar.experiments import SweepConfig, run_sweep


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible Core War evolutionary sweeps from a YAML/JSON config."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sweep.yaml"),
        help="Path to sweep YAML or JSON configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output directory.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for parallel condition/seed runs.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-run progress output.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(message)s",
    )
    cfg = SweepConfig.from_file(args.config)
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)

    csv_path, genomes_path = run_sweep(cfg, verbose=not args.quiet, workers=args.workers)
    print(f"Saved metrics CSV to {csv_path}")
    print(f"Saved best genomes to {genomes_path}")


if __name__ == "__main__":
    main()
