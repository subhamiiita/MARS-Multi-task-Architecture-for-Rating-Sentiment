"""Hyperparameters and the model variants compared in the paper."""

from __future__ import annotations

from dataclasses import dataclass

RATING = "rating"
SENTIMENT = "sentiment"
SENTIMENT_NAMES = ("Negative", "Neutral", "Positive")


@dataclass
class Config:
    # Stated in the paper (Sections 4.2.1 and 4.2.2)
    encoder: str = "distilbert-base-uncased"
    max_length: int = 128
    lr: float = 2e-5
    weight_decay: float = 0.01
    batch_size: int = 16
    epochs: int = 3
    lambda_rating: float = 1.0
    lambda_sentiment: float = 1.0
    grad_clip: float = 1.0
    test_fraction: float = 0.2
    fusion_hidden: int = 256  # W1, Eq. 10
    fusion_dim: int = 128  # W2, Eq. 11

    # Not stated in the paper. embed_dim, head_hidden and mf_dim were chosen so
    # that parameter counts agree with Table 2 (see README).
    embed_dim: int = 128
    head_hidden: int = 64
    dropout: float = 0.1
    val_fraction: float = 0.1  # carved out of the training split
    patience: int = 1
    head_lr: float | None = None  # None: use `lr` for every parameter
    mf_dim: int = 64
    mf_lr: float = 5e-3
    mf_epochs: int = 30
    mf_patience: int = 3

    freeze_encoder: bool = False
    seed: int = 42


@dataclass(frozen=True)
class Variant:
    label: str
    tasks: tuple = (RATING, SENTIMENT)
    use_user: bool = True
    use_product: bool = True
    use_text: bool = True
    use_fusion: bool = True
    is_mf: bool = False


VARIANTS = {
    "multitask": Variant("Multi-Task (Ours)"),
    # Baselines (Section 5.2)
    "mf": Variant("MF", tasks=(RATING,), use_text=False, use_fusion=False, is_mf=True),
    "distilbert_rating": Variant(
        "DistilBERT (Rating)", tasks=(RATING,), use_user=False, use_product=False, use_fusion=False
    ),
    "distilbert_sentiment": Variant(
        "DistilBERT (Sentiment)", tasks=(SENTIMENT,), use_user=False, use_product=False, use_fusion=False
    ),
    "st_rating": Variant("ST-Rating", tasks=(RATING,)),
    "st_sentiment": Variant("ST-Sentiment", tasks=(SENTIMENT,)),
    # Ablations (Section 5.4)
    "no_user": Variant("w/o user embeddings", use_user=False),
    "no_product": Variant("w/o product embeddings", use_product=False),
    "no_text": Variant("w/o text encoder", use_text=False),
    "no_fusion": Variant("w/o fusion layer", use_fusion=False),
}

TABLE2_VARIANTS = (
    "mf",
    "distilbert_rating",
    "distilbert_sentiment",
    "st_rating",
    "st_sentiment",
    "multitask",
)
TABLE3_VARIANTS = ("st_sentiment", "multitask")
TABLE4_VARIANTS = ("multitask", "no_user", "no_product", "no_text", "no_fusion")
