"""Model architecture (Section 4.1) and the matrix factorization baseline."""

from __future__ import annotations

import torch
from torch import nn

from .config import RATING, SENTIMENT, Config, Variant
from .data import UNKNOWN_ID


def _id_embedding(num_ids: int, dim: int, std: float = 0.02) -> nn.Embedding:
    """Embedding table with a fixed zero vector for unknown IDs."""
    embedding = nn.Embedding(num_ids + 1, dim, padding_idx=UNKNOWN_ID)
    nn.init.normal_(embedding.weight, std=std)
    with torch.no_grad():
        embedding.weight[UNKNOWN_ID].zero_()
    return embedding


def _head(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))


class MultiTaskModel(nn.Module):
    """User, product and text representations, fusion layer and task heads.

    Disabling inputs, the fusion layer or one task yields the baselines and
    ablation variants.
    """

    def __init__(
        self,
        num_users: int,
        num_products: int,
        config: Config,
        variant: Variant,
        encoder: nn.Module | None = None,
    ):
        super().__init__()
        if variant.use_text and encoder is None:
            raise ValueError("This variant uses text, so an encoder is required.")
        self.tasks = variant.tasks
        self.freeze_encoder = config.freeze_encoder

        # Eqs. 5-6
        self.user_embedding = _id_embedding(num_users, config.embed_dim) if variant.use_user else None
        self.product_embedding = (
            _id_embedding(num_products, config.embed_dim) if variant.use_product else None
        )
        # Eqs. 7-8
        self.encoder = encoder if variant.use_text else None
        if self.encoder is not None and self.freeze_encoder:
            self.encoder.requires_grad_(False)

        in_dim = config.embed_dim * (int(variant.use_user) + int(variant.use_product))
        if self.encoder is not None:
            in_dim += self.encoder.config.hidden_size
        if in_dim == 0:
            raise ValueError("At least one input must be enabled.")

        # Eqs. 9-11
        if variant.use_fusion:
            self.fusion = nn.Sequential(
                nn.Linear(in_dim, config.fusion_hidden),
                nn.ReLU(),
                nn.Linear(config.fusion_hidden, config.fusion_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            )
            z_dim = config.fusion_dim
        else:
            self.fusion = nn.Dropout(config.dropout)
            z_dim = in_dim

        # Eqs. 12-15
        self.rating_head = _head(z_dim, config.head_hidden, 1) if RATING in self.tasks else None
        self.sentiment_head = (
            _head(z_dim, config.head_hidden, 3) if SENTIMENT in self.tasks else None
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.encoder is not None and self.freeze_encoder:
            self.encoder.eval()  # keep dropout off inside a frozen encoder
        return self

    def forward(self, user, product, input_ids=None, attention_mask=None) -> dict:
        """Return "z" plus "rating" and/or "sentiment_logits"."""
        features = []
        if self.user_embedding is not None:
            features.append(self.user_embedding(user))
        if self.product_embedding is not None:
            features.append(self.product_embedding(product))
        if self.encoder is not None:
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            features.append(hidden.last_hidden_state[:, 0])  # [CLS]
        z = self.fusion(torch.cat(features, dim=-1))

        outputs = {"z": z}
        if self.rating_head is not None:
            outputs["rating"] = 4.0 * torch.sigmoid(self.rating_head(z).squeeze(-1)) + 1.0
        if self.sentiment_head is not None:
            # Logits: softmax (Eq. 15) is applied inside the loss and at inference.
            outputs["sentiment_logits"] = self.sentiment_head(z)
        return outputs


class MatrixFactorization(nn.Module):
    """r = global mean + user bias + product bias + <user factors, product factors>."""

    tasks = (RATING,)

    def __init__(self, num_users: int, num_products: int, dim: int, global_mean: float = 3.0):
        super().__init__()
        self.user_factors = _id_embedding(num_users, dim, std=0.01)
        self.product_factors = _id_embedding(num_products, dim, std=0.01)
        self.user_bias = _id_embedding(num_users, 1, std=0.0)
        self.product_bias = _id_embedding(num_products, 1, std=0.0)
        self.register_buffer("global_mean", torch.tensor(float(global_mean)))

    def forward(self, user, product, input_ids=None, attention_mask=None) -> dict:
        interaction = (self.user_factors(user) * self.product_factors(product)).sum(-1)
        rating = (
            self.global_mean
            + self.user_bias(user).squeeze(-1)
            + self.product_bias(product).squeeze(-1)
            + interaction
        )
        if not self.training:
            rating = rating.clamp(1.0, 5.0)
        return {"rating": rating}


def build_model(
    num_users: int,
    num_products: int,
    config: Config,
    variant: Variant,
    encoder: nn.Module | None = None,
    global_mean: float = 3.0,
) -> nn.Module:
    if variant.is_mf:
        return MatrixFactorization(num_users, num_products, config.mf_dim, global_mean)
    return MultiTaskModel(num_users, num_products, config, variant, encoder)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
