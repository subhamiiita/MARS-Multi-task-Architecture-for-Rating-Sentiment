"""Train and test one model variant.

    python train.py --data data/reviews.csv --variant multitask
"""

import argparse
import json

from mars.cli import add_training_arguments, config_from_arguments, limit_rows
from mars.config import VARIANTS
from mars.data import load_processed
from mars.engine import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--variant", default="multitask", choices=list(VARIANTS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", help="default: runs/<variant>/seed<seed>")
    args = parser.parse_args()

    df = limit_rows(load_processed(args.data), args.limit)
    output_dir = args.output_dir or f"runs/{args.variant}/seed{args.seed}"
    results = run_experiment(
        df, args.variant, config_from_arguments(args, args.seed), output_dir, args.device
    )
    print(json.dumps(results["test"], indent=2))
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
