"""Clean a raw review file and print the Table 1 statistics.

    python prepare_data.py --input data/raw/reviews.csv --output data/reviews.csv
"""

import argparse
from pathlib import Path

from mars.config import SENTIMENT_NAMES
from mars.data import COLUMN_CANDIDATES, dataset_statistics, preprocess, read_raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV, TSV or JSON-lines, optionally .gz")
    parser.add_argument("--output", default="data/reviews.csv")
    for key in COLUMN_CANDIDATES:
        parser.add_argument(f"--{key}-column", help=f"source column for the {key}")
    args = parser.parse_args()

    raw = read_raw(args.input)
    overrides = {key: getattr(args, f"{key}_column") for key in COLUMN_CANDIDATES}
    df = preprocess(raw, overrides)
    if df.empty:
        raise SystemExit("No usable reviews after preprocessing. Check the column names.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    stats = dataset_statistics(df)
    total = stats["reviews"]
    print(f"Total reviews:      {len(raw):,}")
    print(f"After filtering:    {total:,}")
    print(f"Users:              {stats['users']:,}")
    print(f"Products:           {stats['products']:,}")
    print(f"Avg length (words): {stats['average_words']:.1f}")
    for star, count in stats["rating_counts"].items():
        print(f"{star} star:             {count:,} ({count / total:.1%})")
    for name, count in zip(SENTIMENT_NAMES, stats["sentiment_counts"]):
        print(f"{name + ':':<20}{count:,} ({count / total:.1%})")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
