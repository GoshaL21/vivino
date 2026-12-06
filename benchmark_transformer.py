"""Step 1 benchmark: token lengths and MPS step timing for distilroberta-base (no long run).

  PYTORCH_ENABLE_MPS_FALLBACK=1 python benchmark_transformer.py
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from wine_training import load_reviews, split_reviews

SEED = 42


def time_steps(model, tokenizer, texts, ratings, max_length, batch, steps, device, train=True):
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    model.train(train)
    times, tokens = [], []
    for step in range(steps + 3):                       # 3 warm-up steps are not timed
        idx = rng.choice(len(texts), batch, replace=False)
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        y = torch.tensor(ratings[idx], dtype=torch.float32, device=device)
        start = time.perf_counter()
        if train:
            out = model(**enc).logits.squeeze(-1)
            loss = torch.nn.functional.huber_loss(out, y, delta=1.0)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        else:
            with torch.no_grad():
                model(**enc)
        torch.mps.synchronize() if device == "mps" else None
        if step >= 3:
            times.append(time.perf_counter() - start)
            tokens.append(enc["input_ids"].shape[1])
    return float(np.median(times)), float(np.mean(times)), float(np.mean(tokens))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilroberta-base")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--out", type=Path, default=Path("results/finetune/benchmark.json"))
    args = parser.parse_args()
    torch.manual_seed(SEED)
    reviews = load_reviews(Path("data/wine_reviews_flat.jsonl"))
    splits, _ = split_reviews(reviews, SEED)
    texts = [r.text for r in reviews]
    ratings = np.asarray([r.rating for r in reviews], dtype=np.float32)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    lengths = np.asarray([len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]])
    pct = {f"p{p}": float(np.percentile(lengths, p)) for p in (50, 75, 90, 95, 99)}
    pct["max"] = int(lengths.max())
    share_over = {str(m): float((lengths > m).mean()) for m in (64, 96, 128, 160, 192, 256)}
    print("token lengths", pct, "share truncated", share_over, flush=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    timings = []
    for max_length, batch in ((128, 16), (128, 32), (192, 32), (256, 32)):
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)
        med, mean, tok = time_steps(model, tokenizer, texts, ratings, max_length, batch, args.steps, device)
        inf_med, _, _ = time_steps(model, tokenizer, texts, ratings, max_length, 64, 10, device, train=False)
        steps_per_epoch_train = int(np.ceil(len(splits["train"]) / batch))
        row = {"max_length": max_length, "batch": batch, "train_step_s_median": med, "train_step_s_mean": mean,
               "mean_padded_tokens": tok, "train_epoch_min_on_train_split": mean * steps_per_epoch_train / 60,
               "inference_batch64_s": inf_med,
               "inference_min_per_10k_reviews": inf_med * 10000 / 64 / 60}
        timings.append(row)
        print(json.dumps(row), flush=True)
        del model
        torch.mps.empty_cache() if device == "mps" else None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "model": args.model, "device": device, "machine": platform.machine(), "torch": torch.__version__,
        "rows": len(texts), "split_rows": {k: int(len(v)) for k, v in splits.items()},
        "token_length_percentiles": pct, "share_longer_than": share_over, "timings": timings}, indent=2) + "\n")
