"""Draw Figure 2 (loss curves) and Figure 3 (t-SNE of the fused representation).

    python visualize.py --run-dir runs/multitask/seed42 --data data/reviews.csv
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from mars.cli import limit_rows  # noqa: E402
from mars.config import RATING, SENTIMENT, SENTIMENT_NAMES, VARIANTS  # noqa: E402
from mars.data import Collator, load_processed  # noqa: E402
from mars.engine import load_run, prepare_splits  # noqa: E402


def plot_losses(history, tasks, path):
    panels = {
        RATING: ("Rating prediction loss", "MSE loss", "mse"),
        SENTIMENT: ("Sentiment classification loss", "Cross-entropy loss", "cross_entropy"),
    }
    figure, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4), squeeze=False)
    epochs = [r["epoch"] for r in history]
    for axis, task in zip(axes[0], tasks):
        title, ylabel, key = panels[task]
        axis.plot(epochs, [r[f"train_{task}_loss"] for r in history], "o-", label="Train")
        axis.plot(epochs, [r["val"][key] for r in history], "s--", label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel, xticks=epochs)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


@torch.no_grad()
def fused_representations(model, loader, device):
    z, ratings, sentiments = [], [], []
    for batch in loader:
        ratings.append(batch["rating"])
        sentiments.append(batch["sentiment"])
        inputs = {k: v.to(device) for k, v in batch.items()}
        outputs = model(
            inputs["user"], inputs["product"], inputs.get("input_ids"), inputs.get("attention_mask")
        )
        z.append(outputs["z"].cpu())
    return torch.cat(z).numpy(), torch.cat(ratings).numpy(), torch.cat(sentiments).numpy()


def plot_tsne(z, ratings, sentiments, path, seed):
    points = TSNE(
        n_components=2, perplexity=min(30.0, (len(z) - 1) / 3), init="pca", random_state=seed
    ).fit_transform(z)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    stars = np.rint(ratings)
    for star in range(1, 6):
        mask = stars == star
        axes[0].scatter(*points[mask].T, s=8, alpha=0.6, label=f"{star} star")
    for label, name in enumerate(SENTIMENT_NAMES):
        mask = sentiments == label
        axes[1].scatter(*points[mask].T, s=8, alpha=0.6, label=name)
    for axis, title in zip(axes, ("(a) Colored by rating", "(b) Colored by sentiment")):
        axis.set(title=title, xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data", required=True, help="the same CSV that was used for training")
    parser.add_argument("--limit", type=int, help="the same --limit that was used for training")
    parser.add_argument("--max-points", type=int, default=2000, help="test reviews in t-SNE")
    parser.add_argument("--device")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    model, tokenizer, state, config, device = load_run(run_dir, args.device)
    if VARIANTS[state["variant"]].is_mf:
        raise SystemExit("Matrix factorization has no fused representation to plot.")

    history = json.loads((run_dir / "history.json").read_text())
    plot_losses(history, VARIANTS[state["variant"]].tasks, run_dir / "figure2_losses.png")

    df = limit_rows(load_processed(args.data), args.limit)
    splits, _, _ = prepare_splits(df, config, tokenizer)
    test = splits["test"]
    if len(test) > args.max_points:
        chosen = np.random.default_rng(config.seed).choice(len(test), args.max_points, replace=False)
        test = torch.utils.data.Subset(test, chosen.tolist())
    loader = DataLoader(
        test,
        batch_size=config.batch_size,
        collate_fn=Collator(tokenizer.pad_token_id if tokenizer else 0),
    )
    plot_tsne(
        *fused_representations(model, loader, device), run_dir / "figure3_tsne.png", config.seed
    )
    print(f"Saved figure2_losses.png and figure3_tsne.png to {run_dir}")


if __name__ == "__main__":
    main()
