"""Offline tests. A tiny randomly initialised DistilBERT replaces the real one.

    python -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast

from mars.config import SENTIMENT_NAMES, VARIANTS, Config
from mars.data import (
    build_id_map,
    encode_ids,
    load_processed,
    preprocess,
    sentiment_from_rating,
    stratified_split,
)
from mars.engine import load_run, prepare_splits, run_experiment
from mars.metrics import rating_metrics, sentiment_metrics
from mars.model import build_model, count_parameters
from mars.report import build_tables

WORDS = ["bad", "awful", "okay", "average", "great", "love", "it", "product"]


def synthetic_reviews(n=100, seed=0):
    rng = np.random.default_rng(seed)
    ratings = rng.integers(1, 6, size=n)
    text_for = {1: "awful product", 2: "bad product", 3: "okay product", 4: "great", 5: "love it"}
    return pd.DataFrame(
        {
            "user_id": [f"u{i}" for i in rng.integers(0, 15, size=n)],
            "product_id": [f"p{i}" for i in rng.integers(0, 8, size=n)],
            "rating": ratings,
            "text": [text_for[int(r)] for r in ratings],
        }
    )


class DataTests(unittest.TestCase):
    def test_sentiment_mapping(self):
        self.assertEqual(sentiment_from_rating([1, 2, 3, 4, 5]).tolist(), [0, 0, 1, 2, 2])

    def test_preprocess_concatenates_and_filters(self):
        raw = pd.DataFrame(
            {
                "reviews.username": ["a", None, "c", "d", "e"],
                "asins": ["x", "y", "z", "w", "v"],
                "reviews.rating": ["5", "3", None, "2", "9"],
                "reviews.title": ["Nice", None, "t", None, "t"],
                "reviews.text": ["works\nwell", "fine", "text", "  ", "text"],
            }
        )
        out = preprocess(raw)
        self.assertEqual(out["text"].tolist(), ["Nice works well", "fine"])
        self.assertEqual(out["user_id"].tolist(), ["a", ""])

    def test_processed_file_keeps_literal_na_strings(self):
        df = pd.DataFrame(
            {"user_id": ["007"], "product_id": [""], "rating": [4], "text": ["None"]}
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reviews.csv"
            df.to_csv(path, index=False)
            loaded = load_processed(path)
        self.assertEqual(loaded.loc[0, "user_id"], "007")
        self.assertEqual(loaded.loc[0, "text"], "None")

    def test_split_is_disjoint_complete_and_stratified(self):
        labels = np.array([0] * 100 + [1] * 50 + [2] * 850)
        train, val, test = stratified_split(labels, 0.2, 0.1, seed=1)
        combined = np.concatenate([train, val, test])
        self.assertEqual(sorted(combined.tolist()), list(range(1000)))
        self.assertEqual(np.bincount(labels[test]).tolist(), [20, 10, 170])
        self.assertEqual(np.bincount(labels[val]).tolist(), [8, 4, 68])

    def test_unknown_and_unseen_ids_map_to_zero(self):
        id_map = build_id_map(["b", "a", "", "a"])
        self.assertEqual(id_map, {"a": 1, "b": 2})
        self.assertEqual(encode_ids(["a", "zzz", ""], id_map).tolist(), [1, 0, 0])
        df = synthetic_reviews()
        splits, _, _ = prepare_splits(df, Config())
        for name in ("val", "test"):
            seen = set(splits["train"].users.tolist()) | {0}
            self.assertTrue(set(splits[name].users.tolist()) <= seen)


class MetricTests(unittest.TestCase):
    def test_rating_metrics(self):
        result = rating_metrics([1, 3, 5], [2, 3, 3])
        self.assertAlmostEqual(result["rmse"], np.sqrt(5 / 3))
        self.assertAlmostEqual(result["mae"], 1.0)

    def test_sentiment_metrics(self):
        result = sentiment_metrics([0, 0, 1, 2], [0, 1, 1, 1])
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["per_class"]["Neutral"]["precision"], 1 / 3)
        self.assertEqual(result["per_class"]["Positive"]["f1"], 0.0)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.5 + 0) / 3)


class ModelTests(unittest.TestCase):
    def test_parameter_counts_match_table_2(self):
        with torch.device("meta"):
            for name, expected in (("mf", 0.4), ("distilbert_rating", 66.4), ("multitask", 67.5)):
                variant = VARIANTS[name]
                encoder = DistilBertModel(DistilBertConfig()) if variant.use_text else None
                model = build_model(5432, 1200, Config(), variant, encoder)
                self.assertEqual(round(count_parameters(model) / 1e6, 1), expected, name)

    def test_outputs_and_unknown_embedding(self):
        encoder = DistilBertModel(
            DistilBertConfig(vocab_size=20, dim=16, hidden_dim=32, n_layers=1, n_heads=2)
        )
        model = build_model(4, 3, Config(), VARIANTS["multitask"], encoder)
        out = model(
            torch.tensor([0, 4]),
            torch.tensor([3, 0]),
            torch.ones(2, 5, dtype=torch.long),
            torch.ones(2, 5, dtype=torch.long),
        )
        self.assertEqual(tuple(out["z"].shape), (2, 128))
        self.assertEqual(tuple(out["sentiment_logits"].shape), (2, 3))
        self.assertTrue(((out["rating"] >= 1) & (out["rating"] <= 5)).all())
        self.assertEqual(model.user_embedding.weight[0].abs().sum().item(), 0.0)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.encoder_dir = root / "tiny-encoder"
        cls.encoder_dir.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
        vocab_file = root / "vocab.txt"
        vocab_file.write_text("\n".join(vocab))
        DistilBertTokenizerFast(vocab_file=str(vocab_file)).save_pretrained(cls.encoder_dir)
        DistilBertModel(
            DistilBertConfig(vocab_size=len(vocab), dim=16, hidden_dim=32, n_layers=1, n_heads=2)
        ).save_pretrained(cls.encoder_dir)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def config(self):
        return Config(encoder=str(self.encoder_dir), epochs=2, mf_epochs=2, batch_size=16)

    def test_every_variant_trains_and_reports(self):
        results = {}
        for name, variant in VARIANTS.items():
            with self.subTest(variant=name):
                result = run_experiment(
                    synthetic_reviews(),
                    name,
                    self.config(),
                    self.root / name,
                    device="cpu",
                    log=lambda message: None,
                )
                results[name] = [result]
                self.assertEqual("rmse" in result["test"], "rating" in variant.tasks)
                self.assertEqual("accuracy" in result["test"], "sentiment" in variant.tasks)
                json.loads((self.root / name / "history.json").read_text())
        report = build_tables(results, SENTIMENT_NAMES)
        for heading in ("Table 2", "Table 3", "Table 4"):
            self.assertIn(heading, report)

    def test_reloaded_model_gives_identical_predictions(self):
        folder = self.root / "reload"
        run_experiment(
            synthetic_reviews(),
            "multitask",
            self.config(),
            folder,
            device="cpu",
            log=lambda message: None,
        )
        first = load_run(folder, "cpu")[0]
        second = load_run(folder, "cpu")[0]
        inputs = (
            torch.tensor([1]),
            torch.tensor([1]),
            torch.tensor([[2, 9, 3]]),
            torch.tensor([[1, 1, 1]]),
        )
        with torch.no_grad():
            self.assertTrue(torch.equal(first(*inputs)["rating"], second(*inputs)["rating"]))


if __name__ == "__main__":
    unittest.main()
