"""Command-line options shared by the training scripts."""

from __future__ import annotations

import argparse

from .config import Config


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    defaults = Config()
    parser.add_argument("--data", required=True, help="CSV produced by prepare_data.py")
    parser.add_argument("--encoder", default=defaults.encoder, help="model name or local path")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--max-length", type=int, default=defaults.max_length)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument(
        "--head-lr",
        type=float,
        default=None,
        help="separate learning rate for non-encoder parameters (default: same as --lr)",
    )
    parser.add_argument("--embed-dim", type=int, default=defaults.embed_dim)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--lambda-rating", type=float, default=defaults.lambda_rating)
    parser.add_argument("--lambda-sentiment", type=float, default=defaults.lambda_sentiment)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--limit", type=int, help="use a random subset of this many reviews")
    parser.add_argument("--device", help="cuda, mps or cpu (default: auto)")


def config_from_arguments(args: argparse.Namespace, seed: int) -> Config:
    names = (
        "encoder",
        "epochs",
        "batch_size",
        "max_length",
        "lr",
        "head_lr",
        "embed_dim",
        "dropout",
        "lambda_rating",
        "lambda_sentiment",
        "freeze_encoder",
    )
    return Config(seed=seed, **{name: getattr(args, name) for name in names})


def limit_rows(df, limit: int | None):
    if limit is None or limit >= len(df):
        return df
    return df.sample(n=limit, random_state=0).reset_index(drop=True)
