"""Loading, preprocessing (Section 4.2.1) and batching of review data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Candidate source column names, in order of preference.
COLUMN_CANDIDATES = {
    "user": ("user_id", "reviewerID", "reviews.username", "customer_id"),
    "product": ("product_id", "parent_asin", "asin", "asins", "id"),
    "rating": ("rating", "overall", "reviews.rating", "star_rating"),
    "title": ("title", "summary", "reviews.title", "review_headline"),
    "text": ("text", "reviewText", "reviews.text", "review_body"),
}
REQUIRED_COLUMNS = ("user", "product", "rating", "text")
UNKNOWN_ID = 0


def read_raw(path: str) -> pd.DataFrame:
    """Read CSV, TSV or JSON-lines (optionally gzip-compressed)."""
    name = str(path).lower()
    if name.endswith(".gz"):
        name = name[:-3]
    if name.endswith((".jsonl", ".json")):
        return pd.read_json(path, lines=True, dtype=False)
    sep = "\t" if name.endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, na_values=[""])


def resolve_columns(df: pd.DataFrame, overrides: dict | None = None) -> dict:
    overrides = overrides or {}
    columns = {}
    for key, candidates in COLUMN_CANDIDATES.items():
        chosen = overrides.get(key)
        if chosen is not None and chosen not in df.columns:
            raise ValueError(f"Column '{chosen}' not found. Available: {list(df.columns)}")
        if chosen is None:
            chosen = next((c for c in candidates if c in df.columns), None)
        if chosen is None and key in REQUIRED_COLUMNS:
            raise ValueError(
                f"Could not find a '{key}' column. Pass --{key}-column. Available: {list(df.columns)}"
            )
        columns[key] = chosen
    return columns


def _clean_strings(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def preprocess(df: pd.DataFrame, overrides: dict | None = None) -> pd.DataFrame:
    """Return columns user_id, product_id, rating, text.

    Title and body are concatenated, and rows without a valid 1-5 rating or
    without any text are removed. A missing user or product ID is kept as "".
    """
    columns = resolve_columns(df, overrides)
    body = _clean_strings(df[columns["text"]])
    if columns["title"] is not None:
        title = _clean_strings(df[columns["title"]])
    else:
        title = pd.Series("", index=df.index)
    out = pd.DataFrame(
        {
            "user_id": _clean_strings(df[columns["user"]]),
            "product_id": _clean_strings(df[columns["product"]]),
            "rating": pd.to_numeric(df[columns["rating"]], errors="coerce"),
            # Collapse newlines and runs of spaces.
            "text": (title + " " + body).str.split().str.join(" "),
        }
    )
    valid = out["rating"].between(1, 5) & (out["text"] != "")
    return out[valid].reset_index(drop=True)


def load_processed(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        dtype={"user_id": str, "product_id": str, "text": str},
        keep_default_na=False,
    )
    missing = {"user_id", "product_id", "rating", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}. Run prepare_data.py first.")
    return df


def sentiment_from_rating(ratings) -> np.ndarray:
    """Eq. 1: 0 negative (r <= 2), 1 neutral (r = 3), 2 positive (r >= 4).

    The paper defines the mapping on integer stars. A fractional rating strictly
    between 2 and 4 is treated as neutral.
    """
    ratings = np.asarray(ratings, dtype=float)
    return np.where(ratings <= 2, 0, np.where(ratings >= 4, 2, 1)).astype(np.int64)


def stratified_split(labels, test_fraction: float, val_fraction: float, seed: int):
    """Return (train, val, test) index arrays, stratified by label.

    `val_fraction` is a fraction of what remains after the test split.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        n_test = int(round(len(indices) * test_fraction))
        n_val = int(round((len(indices) - n_test) * val_fraction))
        test.append(indices[:n_test])
        val.append(indices[n_test : n_test + n_val])
        train.append(indices[n_test + n_val :])
    return tuple(rng.permutation(np.concatenate(part)) for part in (train, val, test))


def build_id_map(values) -> dict:
    """Label-encode IDs from 1 upwards. Index 0 is reserved for unknown IDs."""
    unique = sorted({str(v) for v in values} - {""})
    return {value: index for index, value in enumerate(unique, start=1)}


def encode_ids(values, id_map: dict) -> np.ndarray:
    return np.array([id_map.get(str(v), UNKNOWN_ID) for v in values], dtype=np.int64)


def mask_unseen(ids: np.ndarray, train_ids: np.ndarray) -> np.ndarray:
    """Map IDs that never occur in training to the unknown index."""
    return np.where(np.isin(ids, train_ids), ids, UNKNOWN_ID)


class ReviewDataset(Dataset):
    def __init__(self, users, products, ratings, tokens=None):
        self.users = users
        self.products = products
        self.ratings = np.asarray(ratings, dtype=np.float32)
        self.sentiments = sentiment_from_rating(ratings)
        self.tokens = tokens  # list of token ID lists, or None for text-free models

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, index):
        item = {
            "user": self.users[index],
            "product": self.products[index],
            "rating": self.ratings[index],
            "sentiment": self.sentiments[index],
        }
        if self.tokens is not None:
            item["input_ids"] = self.tokens[index]
        return item


def tokenize(tokenizer, texts, max_length: int) -> list:
    return tokenizer(list(texts), truncation=True, max_length=max_length)["input_ids"]


class Collator:
    """Stack a list of items, padding token IDs to the longest in the batch."""

    def __init__(self, pad_token_id: int = 0):
        self.pad_token_id = pad_token_id

    def __call__(self, items):
        batch = {
            "user": torch.tensor([i["user"] for i in items], dtype=torch.long),
            "product": torch.tensor([i["product"] for i in items], dtype=torch.long),
            "rating": torch.tensor([i["rating"] for i in items], dtype=torch.float),
            "sentiment": torch.tensor([i["sentiment"] for i in items], dtype=torch.long),
        }
        if "input_ids" in items[0]:
            length = max(len(i["input_ids"]) for i in items)
            input_ids = torch.full((len(items), length), self.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(items), length), dtype=torch.long)
            for row, item in enumerate(items):
                n = len(item["input_ids"])
                input_ids[row, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
                attention_mask[row, :n] = 1
            batch["input_ids"] = input_ids
            batch["attention_mask"] = attention_mask
        return batch


def dataset_statistics(df: pd.DataFrame) -> dict:
    """The quantities reported in Table 1."""
    ratings = df["rating"].to_numpy(dtype=float)
    sentiments = sentiment_from_rating(ratings)
    return {
        "reviews": len(df),
        "users": len(build_id_map(df["user_id"])),
        "products": len(build_id_map(df["product_id"])),
        "average_words": float(df["text"].str.split().str.len().mean()),
        "rating_counts": {star: int((np.rint(ratings) == star).sum()) for star in range(1, 6)},
        "sentiment_counts": [int((sentiments == k).sum()) for k in range(3)],
    }
