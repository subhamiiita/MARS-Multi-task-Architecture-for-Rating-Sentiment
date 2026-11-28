"""Predict the rating and sentiment of one review with a trained model.

    python predict.py --run-dir runs/multitask/seed42 --text "Great tablet, kids love it"
"""

import argparse
import json

import torch

from mars.config import SENTIMENT_NAMES
from mars.data import Collator, encode_ids, tokenize
from mars.engine import load_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--text", default="")
    parser.add_argument("--user", default="", help="user ID; unknown IDs are allowed")
    parser.add_argument("--product", default="", help="product ID; unknown IDs are allowed")
    parser.add_argument("--device")
    args = parser.parse_args()

    model, tokenizer, state, config, device = load_run(args.run_dir, args.device)
    item = {
        "user": encode_ids([args.user], state["user_map"])[0],
        "product": encode_ids([args.product], state["product_map"])[0],
        "rating": 0.0,  # unused at inference
        "sentiment": 0,  # unused at inference
    }
    if tokenizer is not None:
        if not args.text.strip():
            raise SystemExit("This model reads review text. Pass --text.")
        item["input_ids"] = tokenize(tokenizer, [args.text], config.max_length)[0]
    batch = Collator(tokenizer.pad_token_id if tokenizer else 0)([item])
    batch = {k: v.to(device) for k, v in batch.items()}

    with torch.no_grad():
        outputs = model(
            batch["user"], batch["product"], batch.get("input_ids"), batch.get("attention_mask")
        )
    result = {}
    if "rating" in outputs:
        result["rating"] = round(outputs["rating"].item(), 3)
    if "sentiment_logits" in outputs:
        probabilities = outputs["sentiment_logits"].softmax(-1)[0].tolist()
        result["sentiment"] = SENTIMENT_NAMES[probabilities.index(max(probabilities))]
        result["probabilities"] = {n: round(p, 4) for n, p in zip(SENTIMENT_NAMES, probabilities)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
