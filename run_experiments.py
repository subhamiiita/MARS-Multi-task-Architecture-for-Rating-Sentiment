"""Run the baselines and ablations and write Tables 2, 3 and 4.

    python run_experiments.py --data data/reviews.csv --seeds 42 43 44
"""

import argparse
from pathlib import Path

from mars.cli import add_training_arguments, config_from_arguments, limit_rows
from mars.config import (
    SENTIMENT_NAMES,
    TABLE2_VARIANTS,
    TABLE3_VARIANTS,
    TABLE4_VARIANTS,
    VARIANTS,
)
from mars.data import load_processed
from mars.engine import run_experiment
from mars.report import build_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument(
        "--variants", nargs="+", choices=list(VARIANTS), help="default: every variant"
    )
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()

    df = limit_rows(load_processed(args.data), args.limit)
    wanted = args.variants or list(
        dict.fromkeys(TABLE2_VARIANTS + TABLE3_VARIANTS + TABLE4_VARIANTS)
    )
    output_dir = Path(args.output_dir)
    results = {}
    for name in wanted:
        results[name] = [
            run_experiment(
                df,
                name,
                config_from_arguments(args, seed),
                output_dir / name / f"seed{seed}",
                args.device,
            )
            for seed in args.seeds
        ]

    report = build_tables(results, SENTIMENT_NAMES)
    (output_dir / "tables.md").write_text(report)
    print(report)
    print(f"Saved to {output_dir / 'tables.md'}")


if __name__ == "__main__":
    main()
