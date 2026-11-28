"""Evaluation metrics (Section 4.3)."""

from __future__ import annotations

import numpy as np

from .config import SENTIMENT_NAMES


def rating_metrics(true, predicted) -> dict:
    error = np.asarray(true, dtype=float) - np.asarray(predicted, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
    }


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def sentiment_metrics(true, predicted) -> dict:
    """Accuracy, per-class precision/recall/F1, and macro and weighted F1."""
    true = np.asarray(true)
    predicted = np.asarray(predicted)
    per_class = {}
    for label, name in enumerate(SENTIMENT_NAMES):
        true_positive = np.sum((true == label) & (predicted == label))
        precision = _ratio(true_positive, np.sum(predicted == label))
        recall = _ratio(true_positive, np.sum(true == label))
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": _ratio(2 * precision * recall, precision + recall),
            "support": int(np.sum(true == label)),
        }
    f1 = np.array([c["f1"] for c in per_class.values()])
    support = np.array([c["support"] for c in per_class.values()])
    return {
        "accuracy": float(np.mean(true == predicted)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": per_class,
    }
