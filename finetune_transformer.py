"""Fine-tune distilroberta-base to predict the review rating (text only), on MPS.

Stages (each resumable; finished units are skipped on restart):
  tune   train on train, score validation after every epoch, for each learning rate in the grid.
         Choice: the (lr, epoch) with the lowest validation MAE.         -> results/finetune/tuning/
  folds  GroupKFold(5) by wine over train + validation, every fold trained for the chosen fixed
         number of epochs (no early stopping on the held-out fold); saves the fold's
         out-of-fold and test predictions as soon as the fold ends.     -> results/finetune/predictions/
         Test prediction = mean of the 5 fold models.

  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python finetune_transformer.py tune  > results/finetune/tune.log 2>&1 &
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python finetune_transformer.py folds > results/finetune/folds.log 2>&1 &

Target: rating standardized with the train-split mean and SD, MSE loss (R² is the target metric;
Huber would down-weight the rare low ratings). AdamW, weight decay 0.01, linear warm-up over 6% of
the steps then linear decay to 0 over the planned epochs. Length-grouped batches: shuffle, cut into
blocks of 50 batches, sort each block by token length, shuffle the batches.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evaluation import band_metrics, rating_metrics, to_bands
from wine_training import load_reviews, split_reviews

SEED = 42
MODEL = "distilroberta-base"
MAX_LENGTH = 160
BATCH = 32
EVAL_BATCH = 128
MAX_EPOCHS = 3
LEARNING_RATES = (1e-5, 2e-5, 3e-5)
WEIGHT_DECAY = 0.01
WARMUP_SHARE = 0.06
FOLDS = 5
OUT = Path("results/finetune")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def log(message):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE == "mps":
        torch.mps.manual_seed(seed)


def load_data():
    reviews = load_reviews(Path("data/wine_reviews_flat.jsonl"))
    splits, groups = split_reviews(reviews, SEED)
    wines = np.asarray([r.wine_id for r in reviews])
    owner = {}
    for name, idx in splits.items():
        for w in set(wines[idx]):
            assert owner.setdefault(w, name) == name, f"wine {w} is in two splits"
    return dict(texts=[r.text for r in reviews], ratings=np.asarray([r.rating for r in reviews], dtype=np.float64),
                wines=wines, groups=groups, splits=splits)


class Encoder:
    def __init__(self, texts):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.ids = self.tokenizer(texts, truncation=True, max_length=MAX_LENGTH)["input_ids"]
        self.lengths = np.asarray([len(i) for i in self.ids])

    def batch(self, rows):
        enc = self.tokenizer.pad({"input_ids": [self.ids[i] for i in rows]}, return_tensors="pt")
        return {k: v.to(DEVICE) for k, v in enc.items()}


def grouped_batches(rows, lengths, batch, rng):
    perm = rng.permutation(rows)
    batches = []
    for start in range(0, len(perm), batch * 50):
        block = perm[start:start + batch * 50]
        block = block[np.argsort(lengths[block], kind="stable")]
        batches += [block[j:j + batch] for j in range(0, len(block), batch)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def predict(model, encoder, rows, mean, sd):
    model.eval()
    order = np.asarray(rows)[np.argsort(encoder.lengths[rows], kind="stable")]
    out = np.empty(len(order))
    position = {r: i for i, r in enumerate(rows)}
    result = np.empty(len(rows))
    for start in range(0, len(order), EVAL_BATCH):
        chunk = order[start:start + EVAL_BATCH]
        scores = model(**encoder.batch(chunk)).logits.squeeze(-1).float().cpu().numpy()
        out[start:start + len(chunk)] = scores
    for r, s in zip(order, out):
        result[position[r]] = s
    model.train()
    return np.clip(result * sd + mean, 1.0, 5.0)


def train(encoder, ratings, fit_rows, lr, epochs, mean, sd, seed, on_epoch=None):
    """Train a fresh model for `epochs` epochs; call on_epoch(epoch, model) after each epoch."""
    seed_everything(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).to(DEVICE)
    model.train()
    rng = np.random.default_rng(seed)
    steps_per_epoch = int(np.ceil(len(fit_rows) / BATCH))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_SHARE * steps_per_epoch * epochs),
                                                steps_per_epoch * epochs)
    target = torch.tensor((ratings - mean) / sd, dtype=torch.float32)
    for epoch in range(1, epochs + 1):
        start, running = time.perf_counter(), []
        for step, rows in enumerate(grouped_batches(np.asarray(fit_rows), encoder.lengths, BATCH, rng), 1):
            pred = model(**encoder.batch(rows)).logits.squeeze(-1)
            loss = torch.nn.functional.mse_loss(pred, target[rows].to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running.append(loss.item())
            if step % 200 == 0:
                log(f"  lr {lr:g} epoch {epoch} step {step}/{steps_per_epoch} loss {np.mean(running[-200:]):.4f} "
                    f"({time.perf_counter() - start:.0f}s)")
        train_seconds = time.perf_counter() - start
        if on_epoch:
            on_epoch(epoch, model, float(np.mean(running)), train_seconds)
    return model


def score(truth, prediction):
    m = rating_metrics(truth, prediction)
    bands = band_metrics(to_bands(truth), to_bands(prediction), low_score=-prediction)
    return {"mae": m["mae"], "rmse": m["rmse"], "r2": m["r2"], "spearman": m["spearman"],
            "mae_low": m["mae_by_band"]["low"]["mae"], "macro_f1_cut": bands["macro_f1"],
            "low_precision": bands["per_class"]["low"]["precision"], "low_recall": bands["per_class"]["low"]["recall"],
            "low_f1": bands["per_class"]["low"]["f1"], "low_pr_auc": bands["low_pr_auc"]}


def tune(data):
    tuning_dir, pred_dir = OUT / "tuning", OUT / "predictions"
    tuning_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    fit_rows, val_rows = data["splits"]["train"], data["splits"]["validation"]
    y = data["ratings"]
    mean, sd = float(y[fit_rows].mean()), float(y[fit_rows].std())
    encoder = Encoder(data["texts"])
    for lr in LEARNING_RATES:
        done = tuning_dir / f"lr{lr:g}.json"
        if done.exists():
            log(f"lr {lr:g}: already done, skipped")
            continue
        log(f"lr {lr:g}: start ({len(fit_rows)} train rows, {len(val_rows)} validation rows, device {DEVICE})")
        curve, started = [], time.perf_counter()

        def on_epoch(epoch, model, train_loss, train_seconds):
            t0 = time.perf_counter()
            prediction = predict(model, encoder, val_rows, mean, sd)
            row = {"lr": lr, "epoch": epoch, "train_loss": train_loss, "train_seconds": train_seconds,
                   "eval_seconds": time.perf_counter() - t0, **score(y[val_rows], prediction)}
            curve.append(row)
            np.save(pred_dir / f"tune_lr{lr:g}_epoch{epoch}_validation.npy", prediction.astype(np.float32))
            log(f"lr {lr:g} epoch {epoch}: val MAE {row['mae']:.4f} RMSE {row['rmse']:.4f} R2 {row['r2']:.4f} "
                f"Spearman {row['spearman']:.4f} low F1 {row['low_f1']:.3f}")

        train(encoder, y, fit_rows, lr, MAX_EPOCHS, mean, sd, SEED, on_epoch)
        done.write_text(json.dumps({"lr": lr, "target_mean": mean, "target_sd": sd,
                                    "total_seconds": time.perf_counter() - started, "curve": curve}, indent=2) + "\n")
        if DEVICE == "mps":
            torch.mps.empty_cache()
    curves = [row for lr in LEARNING_RATES for row in json.loads((tuning_dir / f"lr{lr:g}.json").read_text())["curve"]]
    best = min(curves, key=lambda r: r["mae"])
    choice = {"lr": best["lr"], "epochs": best["epoch"], "selected_by": "lowest validation MAE",
              "validation": {k: best[k] for k in ("mae", "rmse", "r2", "spearman", "low_f1", "low_precision",
                                                  "low_recall", "low_pr_auc", "macro_f1_cut")},
              "total_minutes": sum(json.loads((tuning_dir / f"lr{lr:g}.json").read_text())["total_seconds"]
                                   for lr in LEARNING_RATES) / 60}
    (tuning_dir / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    with open(tuning_dir / "learning_curves.csv", "w") as f:
        keys = list(curves[0])
        f.write(",".join(keys) + "\n")
        for row in curves:
            f.write(",".join(str(row[k]) for k in keys) + "\n")
    plot_curves(curves, choice, tuning_dir / "learning_curves.png")
    log(f"choice: {choice}")


def plot_curves(curves, choice, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {1e-5: "#257de0", 2e-5: "#f47230", 3e-5: "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for lr in LEARNING_RATES:
        rows = [r for r in curves if r["lr"] == lr]
        for ax, metric in zip(axes, ("mae", "r2")):
            ax.plot([r["epoch"] for r in rows], [r[metric] for r in rows], marker="o", ms=6, lw=2,
                    color=colors[lr], label=f"lr {lr:g}")
    for ax, metric, label in zip(axes, ("mae", "r2"), ("validation MAE (lower is better)", "validation R²")):
        best = [r for r in curves if r["lr"] == choice["lr"] and r["epoch"] == choice["epochs"]][0]
        ax.scatter([best["epoch"]], [best[metric]], s=160, facecolors="none", edgecolors="#191919", lw=1.5,
                   label="chosen", zorder=3)
        ax.set(xlabel="epoch", ylabel=label, xticks=range(1, MAX_EPOCHS + 1))
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("distilroberta-base learning curves (train → validation)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def folds(data):
    # fold_setting.json (the user's final choice) overrides the automatic choice.json if present.
    setting = OUT / "tuning" / "fold_setting.json"
    choice = json.loads((setting if setting.exists() else OUT / "tuning" / "choice.json").read_text())
    lr, epochs = choice["lr"], choice["epochs"]
    pred_dir = OUT / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    development = np.sort(np.concatenate([data["splits"]["train"], data["splits"]["validation"]]))
    test_rows = data["splits"]["test"]
    y = data["ratings"]
    mean, sd = float(y[data["splits"]["train"]].mean()), float(y[data["splits"]["train"]].std())
    encoder = Encoder(data["texts"])
    # Groups = wines (joined when they share an identical review text), as in the official split.
    splitter = GroupKFold(n_splits=FOLDS)
    for fold, (fit_pos, held_pos) in enumerate(splitter.split(development, groups=data["groups"][development])):
        fit_rows, held_rows = development[fit_pos], development[held_pos]
        assert not set(data["wines"][fit_rows]) & set(data["wines"][held_rows]), "wine shared within fold"
        path = pred_dir / f"fold{fold}.npz"
        if path.exists():
            log(f"fold {fold}: already done, skipped")
            continue
        log(f"fold {fold}: start, {len(fit_rows)} fit rows, {len(held_rows)} held-out rows, lr {lr:g}, {epochs} epochs")
        started = time.perf_counter()
        model = train(encoder, y, fit_rows, lr, epochs, mean, sd, SEED + fold,
                      on_epoch=lambda e, m, loss, s: log(f"fold {fold} epoch {e} done, train loss {loss:.4f}, {s:.0f}s"))
        held = predict(model, encoder, held_rows, mean, sd)
        test = predict(model, encoder, test_rows, mean, sd)
        np.savez(path, held_rows=held_rows, held_prediction=held, test_rows=test_rows, test_prediction=test,
                 seconds=time.perf_counter() - started)
        log(f"fold {fold}: saved; held-out MAE {np.abs(y[held_rows] - held).mean():.4f}, "
            f"{(time.perf_counter() - started) / 60:.1f} min")
        del model
        if DEVICE == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "folds"))
    args = parser.parse_args()
    data = load_data()
    log(f"stage {args.stage}: model {MODEL}, max_length {MAX_LENGTH}, batch {BATCH}, device {DEVICE}")
    {"tune": tune, "folds": folds}[args.stage](data)
