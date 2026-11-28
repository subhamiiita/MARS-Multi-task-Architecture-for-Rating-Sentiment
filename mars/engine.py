"""Training, evaluation and checkpointing (Section 4.2)."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .config import RATING, SENTIMENT, VARIANTS, Config
from .data import (
    Collator,
    ReviewDataset,
    build_id_map,
    encode_ids,
    mask_unseen,
    sentiment_from_rating,
    stratified_split,
    tokenize,
)
from .metrics import rating_metrics, sentiment_metrics
from .model import build_model, count_parameters

CHECKPOINT = "model.pt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def prepare_splits(df, config: Config, tokenizer=None):
    """Return ({"train", "val", "test"} datasets, user map, product map)."""
    ratings = df["rating"].to_numpy(dtype=np.float32)
    indices = stratified_split(
        sentiment_from_rating(ratings), config.test_fraction, config.val_fraction, config.seed
    )
    if any(len(part) == 0 for part in indices):
        raise ValueError("A split is empty. Provide more data.")

    user_map = build_id_map(df["user_id"])
    product_map = build_id_map(df["product_id"])
    users = encode_ids(df["user_id"], user_map)
    products = encode_ids(df["product_id"], product_map)
    # An ID seen only in validation or test has no trained embedding.
    train_indices = indices[0]
    users = mask_unseen(users, users[train_indices])
    products = mask_unseen(products, products[train_indices])

    tokens = tokenize(tokenizer, df["text"], config.max_length) if tokenizer else None
    splits = {
        name: ReviewDataset(
            users[part],
            products[part],
            ratings[part],
            [tokens[i] for i in part] if tokens is not None else None,
        )
        for name, part in zip(("train", "val", "test"), indices)
    }
    return splits, user_map, product_map


def _to_device(batch: dict, device) -> dict:
    return {key: value.to(device) for key, value in batch.items()}


def _forward(model, batch: dict) -> dict:
    return model(
        batch["user"], batch["product"], batch.get("input_ids"), batch.get("attention_mask")
    )


def compute_losses(outputs: dict, batch: dict) -> dict:
    """Eqs. 3-4, unweighted."""
    losses = {}
    if "rating" in outputs:
        losses[RATING] = nn.functional.mse_loss(outputs["rating"], batch["rating"])
    if "sentiment_logits" in outputs:
        losses[SENTIMENT] = nn.functional.cross_entropy(
            outputs["sentiment_logits"], batch["sentiment"]
        )
    return losses


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    ratings, rating_predictions, sentiments, sentiment_predictions = [], [], [], []
    cross_entropy, count = 0.0, 0
    for batch in loader:
        batch = _to_device(batch, device)
        outputs = _forward(model, batch)
        size = len(batch["rating"])
        count += size
        if "rating" in outputs:
            ratings.append(batch["rating"].cpu())
            rating_predictions.append(outputs["rating"].cpu())
        if "sentiment_logits" in outputs:
            cross_entropy += compute_losses(outputs, batch)[SENTIMENT].item() * size
            sentiments.append(batch["sentiment"].cpu())
            sentiment_predictions.append(outputs["sentiment_logits"].argmax(-1).cpu())

    results = {}
    if ratings:
        results.update(
            rating_metrics(torch.cat(ratings).numpy(), torch.cat(rating_predictions).numpy())
        )
        results["mse"] = results["rmse"] ** 2
    if sentiments:
        results.update(
            sentiment_metrics(
                torch.cat(sentiments).numpy(), torch.cat(sentiment_predictions).numpy()
            )
        )
        results["cross_entropy"] = cross_entropy / count
    return results


def _optimizer(model, config: Config, is_mf: bool):
    if is_mf:
        return torch.optim.AdamW(model.parameters(), lr=config.mf_lr, weight_decay=config.weight_decay)
    encoder, rest = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (encoder if name.startswith("encoder.") else rest).append(parameter)
    groups = [{"params": rest, "lr": config.head_lr or config.lr}]
    if encoder:
        groups.append({"params": encoder, "lr": config.lr})
    return torch.optim.AdamW(groups, weight_decay=config.weight_decay)


def run_experiment(df, variant_name: str, config: Config, output_dir, device=None, log=print) -> dict:
    """Train one variant, keep the best epoch on validation data and test it."""
    variant = VARIANTS[variant_name]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(device)
    set_seed(config.seed)

    tokenizer = AutoTokenizer.from_pretrained(config.encoder) if variant.use_text else None
    splits, user_map, product_map = prepare_splits(df, config, tokenizer)
    encoder = AutoModel.from_pretrained(config.encoder) if variant.use_text else None
    model = build_model(
        len(user_map),
        len(product_map),
        config,
        variant,
        encoder,
        global_mean=float(splits["train"].ratings.mean()),
    ).to(device)
    parameters = count_parameters(model)

    collator = Collator(tokenizer.pad_token_id if tokenizer else 0)
    generator = torch.Generator().manual_seed(config.seed)
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=(name == "train"),
            collate_fn=collator,
            generator=generator if name == "train" else None,
        )
        for name, dataset in splits.items()
    }

    optimizer = _optimizer(model, config, variant.is_mf)
    epochs = config.mf_epochs if variant.is_mf else config.epochs
    patience = config.mf_patience if variant.is_mf else config.patience
    weights = {RATING: config.lambda_rating, SENTIMENT: config.lambda_sentiment}
    # Early stopping follows validation RMSE; a sentiment-only model has none,
    # so it follows validation cross-entropy.
    monitor = "rmse" if RATING in variant.tasks else "cross_entropy"

    log(
        f"[{variant_name}] {parameters / 1e6:.2f}M parameters on {device}; "
        + ", ".join(f"{name}={len(data)}" for name, data in splits.items())
    )
    history, best, stale = [], float("inf"), 0
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        totals = {task: 0.0 for task in variant.tasks}
        seen = 0
        for batch in loaders["train"]:
            batch = _to_device(batch, device)
            losses = compute_losses(_forward(model, batch), batch)
            total = sum(weights[task] * loss for task, loss in losses.items())  # Eq. 2
            optimizer.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            size = len(batch["rating"])
            seen += size
            for task, loss in losses.items():
                totals[task] += loss.item() * size

        validation = evaluate(model, loaders["val"], device)
        record = {"epoch": epoch, "val": validation}
        record.update({f"train_{task}_loss": value / seen for task, value in totals.items()})
        history.append(record)
        log(
            f"[{variant_name}] epoch {epoch}/{epochs} "
            + " ".join(f"train_{t}={totals[t] / seen:.4f}" for t in variant.tasks)
            + f" val_{monitor}={validation[monitor]:.4f}"
        )

        if validation[monitor] < best:
            best, stale = validation[monitor], 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(config),
                    "variant": variant_name,
                    "user_map": user_map,
                    "product_map": product_map,
                },
                output_dir / CHECKPOINT,
            )
        else:
            stale += 1
            if stale >= patience:
                log(f"[{variant_name}] early stop after epoch {epoch}")
                break

    if best == float("inf"):
        raise RuntimeError("Validation loss was never finite, so no checkpoint was saved.")
    if variant.use_text:
        tokenizer.save_pretrained(output_dir / "tokenizer")
        encoder.config.save_pretrained(output_dir / "encoder")
    state = torch.load(output_dir / CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])

    results = {
        "variant": variant_name,
        "label": variant.label,
        "seed": config.seed,
        "parameters": parameters,
        "train_seconds": time.time() - started,
        "test": evaluate(model, loaders["test"], device),
    }
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))
    return results


def load_run(run_dir, device=None):
    """Rebuild a trained model from its output directory, without downloads.

    Returns (model, tokenizer or None, checkpoint dict, config, device).
    """
    run_dir = Path(run_dir)
    device = pick_device(device)
    state = torch.load(run_dir / CHECKPOINT, map_location="cpu", weights_only=True)
    config = Config(**state["config"])
    variant = VARIANTS[state["variant"]]
    tokenizer, encoder = None, None
    if variant.use_text:
        tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer")
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(run_dir / "encoder"))
    model = build_model(
        len(state["user_map"]), len(state["product_map"]), config, variant, encoder
    )
    model.load_state_dict(state["model"])
    return model.to(device).eval(), tokenizer, state, config, device
