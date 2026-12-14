"""Figures, the all-experiments table and two small post-hoc analyses for the report.

Reads only saved results and predictions (nothing is retrained except one
LogReg for the word-importance figure, fitted on the training split).
The two analyses never use test labels for choosing anything:
  * ordinal cut points / low-vs-rest threshold chosen on validation
    (or on development out-of-fold predictions for the transformer),
    then applied once to test;
  * most informative words from a LogReg fitted on the training split.

  .venv312/bin/python report/make_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import band_metrics, bootstrap_draws, bootstrap_headline, interval, to_bands  # noqa: E402
from wine_training import load_reviews, split_reviews  # noqa: E402

OUT = ROOT / "report" / "figures"
TABLES = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
R = ROOT / "results"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "svg.fonttype": "path", "figure.dpi": 150,
})
BAND = {"low": "#c0392b", "medium": "#e0a030", "high": "#2e7d5b"}
TEXT, CONTEXT, NEUTRAL = "#3366aa", "#aa5533", "#888888"
FULL, HALF = 6.6, 3.2
numbers = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- data
reviews = load_reviews(ROOT / "data" / "wine_reviews_flat.jsonl")
ratings = np.array([r.rating for r in reviews])
texts = np.array([r.text for r in reviews], dtype=object)
splits, groups = split_reviews(reviews, 42)
s3 = np.load(R / "context/predictions/step3.npz")
folds = [np.load(R / f"finetune/predictions/fold{i}.npz") for i in range(5)]
test_rows, val_rows = s3["test__rows"], s3["validation__rows"]
y_test, y_val = ratings[test_rows], ratings[val_rows]
draws = bootstrap_draws(groups[test_rows], 2000, seed=42)
H_test = np.mean([f["test_prediction"] for f in folds], axis=0)
dev_rows = np.concatenate([f["held_rows"] for f in folds])
H_dev = np.concatenate([f["held_prediction"] for f in folds])

# ---------------------------------------------------------------- Fig: rating distribution
fig, ax = plt.subplots(figsize=(FULL, 2.0))
values, counts = np.unique(ratings, return_counts=True)
colors = [BAND["low"] if v < 3 else BAND["medium"] if v < 4 else BAND["high"] for v in values]
ax.bar(values, counts, width=0.08, color=colors)
for cut in (3, 4):
    ax.axvline(cut - 0.05, color="k", lw=0.6, ls="--")
shares = np.bincount(to_bands(ratings), minlength=3) / len(ratings)
for x, name, share in ((2.0, "low", shares[0]), (3.5, "medium", shares[1]), (4.5, "high", shares[2])):
    ax.text(x, counts.max() * 0.9, f"{name}\n{share:.1%}", ha="center", color=BAND[name], fontsize=8, fontweight="bold")
ax.set_xlabel("Review rating (stars, 0.1 steps)")
ax.set_ylabel("Reviews")
ax.set_xticks(np.arange(1, 5.01, 0.5))
save(fig, "ratings")
numbers["rating_mean"] = float(ratings.mean())
numbers["share_at_4_0_and_4_5"] = float(np.isin(np.round(ratings, 1), [4.0, 4.5]).mean())

# ---------------------------------------------------------------- Fig: cleaning funnel + languages
report = json.loads((ROOT / "data/cleaning_report.json").read_text())
steps = [("Raw reviews", report["input_reviews"], NEUTRAL),
         ("Contains emoji", -report["removed_emoji"], BAND["low"]),
         ("Empty / no letters", -report["removed_empty_or_non_linguistic"], BAND["low"]),
         ("Not English (Lingua)", -report["removed_non_english"], BAND["low"]),
         ("Language uncertain", -report["removed_uncertain_language"], BAND["low"]),
         ("Fewer than 5 words", -report["removed_too_short"], BAND["low"]),
         ("Duplicate in wine", -report["removed_duplicate_review"], BAND["low"]),
         ("Kept", report["kept_reviews"], BAND["high"])]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [1.35, 1]})
running = 0
for i, (label, value, color) in enumerate(steps):
    if i in (0, len(steps) - 1):
        ax.barh(i, value, color=color)
        running = value if i == 0 else running
        ax.text(value + 1500, i, f"{value:,}", va="center", fontsize=7)
    else:
        ax.barh(i, -value, left=running + value, color=color)
        ax.text(running + 1500, i, f"−{-value:,}", va="center", fontsize=7)
        running += value
ax.set_yticks(range(len(steps)), [s[0] for s in steps])
ax.invert_yaxis()
ax.set_xlabel("Reviews")
ax.set_xlim(0, 140_000)
ax.set_xticks([0, 50_000, 100_000], ["0", "50k", "100k"])
ax.set_title("(a) Cleaning steps, in the order applied")
fig.subplots_adjust(wspace=0.55)
languages = sorted(report["removed_non_english_by_language"].items(), key=lambda kv: -kv[1])[:8]
ax2.barh([k.capitalize() for k, _ in languages][::-1], [v for _, v in languages][::-1], color=NEUTRAL)
ax2.set_title("(b) Most common removed languages")
ax2.set_xlabel("Reviews")
save(fig, "cleaning")

# ---------------------------------------------------------------- Fig: text-only model comparison (unified evaluation)
ev = json.loads((R / "evaluation/report.json").read_text())
cls = [m for m, s in ev["models"].items() if s["task"] == "classification"]
reg = [m for m, s in ev["models"].items() if s["task"] == "regression"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.6))
for ax, names, metric, label in ((a1, cls, "macro_f1", "Macro F1 (higher is better)"),
                                 (a2, reg, "mae", "MAE in stars (lower is better)")):
    for i, name in enumerate(names):
        cell = ev["primary_test_ci"][name][metric]
        base = name in (ev["baselines"]["classification"], ev["baselines"]["regression"])
        color = "k" if base else TEXT
        ax.errorbar(cell["point"], i, xerr=[[cell["point"] - cell["ci95"]["low"]], [cell["ci95"]["high"] - cell["point"]]],
                    fmt="o", color=color, ms=4, capsize=2, lw=1)
        seeds = ev["test_across_seeds"][name][metric]["values"]
        ax.scatter(seeds, [i + 0.22] * len(seeds), s=6, color=NEUTRAL, zorder=1)
    ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names])
    ax.invert_yaxis()
    ax.set_xlabel(label)
a1.set_title("(a) Band classifiers")
a2.set_title("(b) Rating regressors")
fig.subplots_adjust(wspace=0.95)
save(fig, "textonly")

# ---------------------------------------------------------------- Fig: overall vs low-band MAE trade-off
ctx = pd.read_csv(R / "context_features_results.csv").set_index("experiment")
ft = pd.read_csv(R / "finetune_results.csv").set_index("experiment")
points = []
for name in reg:
    test = ev["primary_test"][name]
    points.append((name.replace("_", " "), test["mae"], test["mae_by_band"]["low"]["mae"], TEXT, "o"))
for name, label in (("E", "E text+reviewer"), ("G_hgb", "G-HGB")):
    points.append((label, ctx.loc[name, "mae"], ctx.loc[name, "mae_low"], CONTEXT, "s"))
for name, label, color in (("H", "H transformer", TEXT), ("J", "J transf.+rev.+wine", CONTEXT)):
    points.append((label, ft.loc[name, "mae"], ft.loc[name, "mae_low"], color, "D"))
fig, ax = plt.subplots(figsize=(FULL, 2.8))
cluster = {"ridge tfidf", "ridge word char", "svr word char", "ridge minilm"}
for label, x, y, color, marker in points:
    ax.scatter(x, y, color=color, marker=marker, s=22, zorder=3)
    if label not in cluster:
        ax.annotate(label, (x, y), xytext=(5, 2), textcoords="offset points", fontsize=6.8)
ax.annotate("unweighted text-only models\n(Ridge word, Ridge word+char,\nSVR word+char, Ridge MiniLM)", (0.272, 1.73),
            xytext=(0.33, 1.62), fontsize=6.8, arrowprops={"arrowstyle": "-", "lw": 0.5, "color": NEUTRAL})
ax.set_xlabel("Overall MAE (stars)")
ax.set_ylabel("MAE on low reviews (< 3 stars)")
ax.scatter([], [], color=TEXT, label="text only")
ax.scatter([], [], color=CONTEXT, label="text + reviewer/wine")
ax.legend(loc="upper right", frameon=False)
save(fig, "tradeoff")

# ---------------------------------------------------------------- Fig: R² ladder across all model families
rows = [("A", "A dummy", ctx, NEUTRAL), ("B", "B TF-IDF (text)", ctx, TEXT), ("C", "C reviewer only", ctx, CONTEXT),
        ("D", "D wine only", ctx, CONTEXT), ("E", "E text + reviewer", ctx, CONTEXT),
        ("F", "F text + wine", ctx, CONTEXT), ("G", "G text + reviewer + wine", ctx, CONTEXT),
        ("G_hgb", "G-HGB stack", ctx, CONTEXT), ("H", "H fine-tuned transformer (text)", ft, TEXT),
        ("I", "I H + reviewer", ft, CONTEXT), ("J", "J H + reviewer + wine", ft, CONTEXT),
        ("K", "K J + TF-IDF", ft, CONTEXT)]
fig, ax = plt.subplots(figsize=(FULL, 2.9))
for i, (key, label, table, color) in enumerate(rows):
    row = table.loc[key]
    low, high = row.get("r2_ci_low", np.nan), row.get("r2_ci_high", np.nan)
    ax.barh(i, row["r2"], color=color, height=0.6)
    if pd.notna(low):
        ax.errorbar(row["r2"], i, xerr=[[row["r2"] - low], [high - row["r2"]]], color="k", lw=0.8, capsize=2)
    ax.text(max(row["r2"], 0) + 0.012 + (0 if pd.isna(high) else high - row["r2"]), i, f"{row['r2']:.3f}", va="center", fontsize=7)
ax.set_yticks(range(len(rows)), [r[1] for r in rows])
ax.invert_yaxis()
ax.set_xlabel("Test R² on the 1–5 rating (95% wine-bootstrap CI)")
ax.set_xlim(-0.02, 0.55)
ax.axvline(0, color="k", lw=0.5)
save(fig, "r2_ladder")

# ---------------------------------------------------------------- Fig: transformer learning curves
lc = pd.read_csv(R / "finetune/tuning/learning_curves.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.1))
for lr, part in lc.groupby("lr"):
    a1.plot(part["epoch"], part["mae"], marker="o", ms=3, label=f"lr {lr:g}")
    a2.plot(part["epoch"], part["low_f1"], marker="o", ms=3, label=f"lr {lr:g}")
a1.set_title("(a) Validation MAE")
a2.set_title("(b) Validation low-band F1 (cut at 3)")
for ax in (a1, a2):
    ax.set_xlabel("Epoch")
    ax.set_xticks([1, 2, 3])
a1.legend(frameon=False)
save(fig, "learning_curves")

# ---------------------------------------------------------------- Ordinal cut points and low-vs-rest threshold
GRID = np.round(np.arange(2.4, 4.41, 0.02), 2)


def macro_f1(true_bands, pred_bands):
    return band_metrics(true_bands, pred_bands)["macro_f1"]


def choose_cuts(y, pred):
    bands = to_bands(y)
    best = (-1, 3.0, 4.0)
    for c1 in GRID:
        low = pred < c1
        for c2 in GRID[GRID > c1]:
            p = np.where(low, 0, np.where(pred < c2, 1, 2))
            score = macro_f1(bands, p)
            if score > best[0]:
                best = (score, float(c1), float(c2))
    return best


def choose_low_threshold(y, pred):
    is_low = to_bands(y) == 0
    best = (-1, 3.0)
    for t in GRID:
        flagged = pred < t
        tp = (flagged & is_low).sum()
        f1 = 2 * tp / max(flagged.sum() + is_low.sum(), 1)
        if f1 > best[0]:
            best = (f1, float(t))
    return best


def cut(pred, c1, c2):
    return np.where(pred < c1, 0, np.where(pred < c2, 1, 2))


def scored(pred_test, c1, c2, low_t):
    bands = cut(pred_test, c1, c2)
    metrics = band_metrics(to_bands(y_test), bands, low_score=-pred_test)
    samples = bootstrap_headline("classification", y_test, bands, -pred_test, draws)
    flagged = pred_test < low_t
    is_low = to_bands(y_test) == 0
    tp = (flagged & is_low).sum()
    det = {"threshold": low_t, "precision": float(tp / max(flagged.sum(), 1)), "recall": float(tp / is_low.sum()),
           "f1": float(2 * tp / (flagged.sum() + is_low.sum())), "flagged": int(flagged.sum())}
    return {"cuts": [c1, c2], "macro_f1": metrics["macro_f1"], "macro_f1_ci": interval(samples["macro_f1"]),
            "low_f1": metrics["per_class"]["low"]["f1"], "low_f1_ci": interval(samples["low_f1"]),
            "low_precision": metrics["per_class"]["low"]["precision"], "low_recall": metrics["per_class"]["low"]["recall"],
            "medium_f1": metrics["per_class"]["medium"]["f1"], "confusion": metrics["confusion_matrix"],
            "detector": det}


ordinal = {}
for key, label in (("B", "B TF-IDF Ridge"), ("E", "E text + reviewer Ridge"), ("G_hgb", "G-HGB stack")):
    val_pred, test_pred = s3[f"validation__{key}__regression__pred"], s3[f"test__{key}__regression__pred"]
    _, c1, c2 = choose_cuts(y_val, val_pred)
    _, t = choose_low_threshold(y_val, val_pred)
    ordinal[key] = {"label": label, "chosen_on": "validation (models fitted on train)",
                    "fixed": scored(test_pred, 3.0, 4.0, 3.0), "tuned": scored(test_pred, c1, c2, t)}
_, c1, c2 = choose_cuts(ratings[dev_rows], H_dev)
_, t = choose_low_threshold(ratings[dev_rows], H_dev)
ordinal["H"] = {"label": "H fine-tuned transformer", "chosen_on": "out-of-fold predictions on train + validation",
                "fixed": scored(H_test, 3.0, 4.0, 3.0), "tuned": scored(H_test, c1, c2, t)}
numbers["ordinal"] = ordinal

fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
for k, name in enumerate(("low", "medium", "high")):
    mask = to_bands(y_test) == k
    parts = ax.violinplot(H_test[mask], positions=[k], widths=0.8, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor(BAND[name])
        body.set_alpha(0.6)
    ax.scatter([k], [np.median(H_test[mask])], color="k", s=8, zorder=3)
for c, style in ((3, "--"), (4, "--")):
    ax.axhline(c, color="k", lw=0.6, ls=style)
for c in ordinal["H"]["tuned"]["cuts"]:
    ax.axhline(c, color=TEXT, lw=0.8)
ax.set_xticks([0, 1, 2], ["true low", "true medium", "true high"])
ax.set_ylabel("Predicted rating (H, test)")
ax.set_title("(a) H predictions by true band")
ax = axes[1]
labels = [ordinal[k]["label"].split(" ")[0] for k in ordinal]
fixed = [ordinal[k]["fixed"]["macro_f1"] for k in ordinal]
tuned = [ordinal[k]["tuned"]["macro_f1"] for k in ordinal]
x = np.arange(len(labels))
ax.bar(x - 0.18, fixed, 0.36, color=NEUTRAL, label="cut at 3 / 4")
ax.bar(x + 0.18, tuned, 0.36, color=TEXT, label="cuts chosen before test")
for i, k in enumerate(ordinal):
    ci = ordinal[k]["tuned"]["macro_f1_ci"]
    ax.errorbar(x[i] + 0.18, tuned[i], yerr=[[tuned[i] - ci["low"]], [ci["high"] - tuned[i]]], color="k", lw=0.8, capsize=2)
ax.set_xticks(x, labels)
ax.set_ylabel("Test macro F1")
ax.set_ylim(0.3, 0.65)
ax.legend(frameon=False, loc="upper left")
ax.set_title("(b) Bands from regression output")
fig.subplots_adjust(wspace=0.3)
save(fig, "ordinal")

# ---------------------------------------------------------------- Fig: confusion matrices
from sklearn.metrics import precision_recall_curve  # noqa: E402

mats = [("B TF-IDF LogReg (classifier)", band_metrics(to_bands(y_test), s3["test__B__classification__pred"].astype(int))["confusion_matrix"]),
        ("G-HGB stack (classifier)", band_metrics(to_bands(y_test), s3["test__G_hgb__classification__pred"].astype(int))["confusion_matrix"]),
        ("H transformer, tuned cuts", ordinal["H"]["tuned"]["confusion"])]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2))
for ax, (title, m) in zip(axes, mats):
    m = np.array(m)
    norm = m / m.sum(axis=1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({m[i, j]:,})", ha="center", va="center", fontsize=6.5,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(3), ["low", "med", "high"])
    ax.set_yticks(range(3), ["low", "med", "high"])
    ax.set_xlabel("Predicted")
    ax.set_title(title, fontsize=7.5)
axes[0].set_ylabel("True")
save(fig, "confusion")

# ---------------------------------------------------------------- Fig: precision-recall for low vs rest
fig, ax = plt.subplots(figsize=(HALF, 2.5))
is_low = to_bands(y_test) == 0
curves = [("B TF-IDF LogReg", s3["test__B__classification__proba"][:, 0], TEXT, "--"),
          ("G-HGB stack", s3["test__G_hgb__classification__proba"][:, 0], CONTEXT, "--"),
          ("H transformer", -H_test, TEXT, "-")]
from sklearn.metrics import average_precision_score  # noqa: E402

for label, score, color, style in curves:
    p, r, _ = precision_recall_curve(is_low, score)
    ax.plot(r, p, color=color, ls=style, lw=1.1, label=f"{label} (AP {average_precision_score(is_low, score):.2f})")
ax.axhline(is_low.mean(), color=NEUTRAL, lw=0.6, ls=":")
ax.text(0.62, is_low.mean() + 0.02, f"base rate {is_low.mean():.1%}", fontsize=6.5, color=NEUTRAL)
ax.set_xlabel("Recall (low reviews found)")
ax.set_ylabel("Precision")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=6.5, loc="upper right")
save(fig, "pr_low")

# ---------------------------------------------------------------- Fig: reviewer-history buckets
bucket = pd.read_csv(R / "context/r2_gain_by_reviewer_bucket.csv")
fig, ax = plt.subplots(figsize=(HALF, 2.5))
ax.errorbar(range(len(bucket)), bucket["r2_gain"], yerr=[bucket["r2_gain"] - bucket["ci_low"], bucket["ci_high"] - bucket["r2_gain"]],
            fmt="o", color=CONTEXT, capsize=2, ms=4)
ax.set_xticks(range(len(bucket)), [f"{b}\n(n={n:,})" for b, n in zip(bucket["bucket"], bucket["n"])], fontsize=6.5)
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("Reviewer's other ratings on Vivino")
ax.set_ylabel("R² gain, E over B (test)")
save(fig, "reviewer_buckets")

# ---------------------------------------------------------------- Fig: most informative words (train split only)
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from clean_reviews import normalize_review_text  # noqa: E402

train = splits["train"]
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True, max_features=40000)
x_train = vectorizer.fit_transform([normalize_review_text(t)[0].casefold() for t in texts[train]])
model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(x_train, to_bands(ratings[train]))
vocab = np.array(vectorizer.get_feature_names_out())
fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.0))
for ax, k, name in ((axes[0], 0, "low"), (axes[1], 2, "high")):
    order = np.argsort(model.coef_[k])[::-1][:18]
    ax.barh(vocab[order][::-1], model.coef_[k][order][::-1], color=BAND[name])
    ax.set_title(f"({'a' if k == 0 else 'b'}) Strongest evidence for a {name} rating")
    ax.set_xlabel("LogReg coefficient (word TF-IDF, train split)")
save(fig, "words")
numbers["top_words_low"] = vocab[np.argsort(model.coef_[0])[::-1][:25]].tolist()
numbers["top_words_high"] = vocab[np.argsort(model.coef_[2])[::-1][:25]].tolist()

# ---------------------------------------------------------------- All-experiments table (appendix)
rows = []


def add(stage, model, features, target, evaluated_on, macro_f1=None, low_f1=None, mae=None, low_mae=None, r2=None):
    fmt = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    rows.append({"stage": stage, "model": model, "features": features, "target": target, "evaluated_on": evaluated_on,
                 "macro_f1": fmt(macro_f1), "low_f1": fmt(low_f1), "mae": fmt(mae), "low_mae": fmt(low_mae), "r2": fmt(r2)})


base = json.loads((R / "baseline/report.json").read_text())
for m in base["models"]:
    t = m["test"]
    add("S1 baseline", m["model"].replace("_", " "), m["features"], "band", "test (single split)",
        t["macro_f1"], t["classification_report"]["low"]["f1-score"])
regr = json.loads((R / "regression/report.json").read_text())
for m in regr["models"]:
    t = m["test"]
    add("S1 baseline", m["model"].replace("_", " "), m["features"], "rating", "test (single split)",
        mae=t["mae"], low_mae=t["by_rating_band"]["low"]["mae"], r2=t["r2"])
seen = set()
for stage, study in (("S2 CV study", "experiments"), ("S3 MiniLM", "semantic"), ("S4 robust", "robust")):
    for result in json.loads((R / study / "cv_results.json").read_text()):
        spec = result["specification"]
        if spec["name"] in seen:
            continue
        seen.add(spec["name"])
        scores = [f["scores"] for f in result["folds"]]
        if spec["task"] == "classification":
            add(stage, spec["name"].replace("_", " "), spec["features"].replace("_", "+"), "band", "4-fold CV (dev)",
                np.mean([s["macro_f1"] for s in scores]),
                np.mean([s["classification_report"]["low"]["f1-score"] for s in scores]))
        else:
            add(stage, spec["name"].replace("_", " "), spec["features"].replace("_", "+"), "rating", "4-fold CV (dev)",
                mae=np.mean([s["mae"] for s in scores]),
                low_mae=np.mean([s["by_rating_band"]["low"]["mae"] for s in scores]),
                r2=np.mean([s["r2"] for s in scores]))
for name, spec in ev["models"].items():
    t = ev["primary_test"][name]
    if spec["task"] == "classification":
        add("S5 unified eval", name.replace("_", " "), spec["features"].replace("_", "+"), "band", "test (seed 42)",
            t["macro_f1"], t["per_class"]["low"]["f1"])
    else:
        add("S5 unified eval", name.replace("_", " "), spec["features"].replace("_", "+"), "rating", "test (seed 42)",
            t["bands_at_3_and_4"]["macro_f1"], t["bands_at_3_and_4"]["per_class"]["low"]["f1"],
            t["mae"], t["mae_by_band"]["low"]["mae"], t["r2"])
CONTEXT_LABELS = {"A": "dummy (mean / majority)", "B": "word+char TF-IDF", "C": "reviewer features only",
                  "D": "wine features only", "E": "TF-IDF + reviewer", "F": "TF-IDF + wine",
                  "G": "TF-IDF + reviewer + wine", "G_hgb": "HGB stack: OOF text + reviewer + wine",
                  "H": "text predicts y - reviewer mean"}
FINETUNE_LABELS = {"H": "fine-tuned DistilRoBERTa (text)", "I": "HGB: H + reviewer", "J": "HGB: H + reviewer + wine",
                   "K": "HGB: J + TF-IDF prediction"}
for key in ctx.index:
    row = ctx.loc[key]
    name = "Dev" if key == "H" else key.replace("_hgb", "-HGB")
    add("S6 context", name, CONTEXT_LABELS[key], "rating + band", "test",
        row["macro_f1"], row["low_f1"], row["mae"], row["mae_low"], row["r2"])
for key in ("H", "I", "J", "K"):
    row = ft.loc[key]
    add("S7 transformer", key, FINETUNE_LABELS[key], "rating + band", "test",
        row["clf_macro_f1"], row["clf_low_f1"], row["mae"], row["mae_low"], row["r2"])
for key, item in ordinal.items():
    add("S8 ordinal cuts", f"{key.replace('_hgb', '-HGB')} + tuned cuts", f"cuts {item['tuned']['cuts'][0]:.2f} / {item['tuned']['cuts'][1]:.2f}",
        "band from rating", "test", item["tuned"]["macro_f1"], item["tuned"]["low_f1"])
pd.DataFrame(rows).to_csv(TABLES / "all_experiments.csv", index=False)
numbers["all_experiments_rows"] = len(rows)

(ROOT / "report" / "numbers.json").write_text(json.dumps(numbers, indent=2, default=float) + "\n")
print(json.dumps({k: v for k, v in numbers.items() if k != "ordinal"}, indent=1, default=float))
for key, item in ordinal.items():
    f, t = item["fixed"], item["tuned"]
    print(f"{key:6s} fixed F1 {f['macro_f1']:.3f} low {f['low_f1']:.2f} | tuned cuts {t['cuts']} F1 {t['macro_f1']:.3f} "
          f"[{t['macro_f1_ci']['low']:.3f},{t['macro_f1_ci']['high']:.3f}] low F1 {t['low_f1']:.2f} P {t['low_precision']:.2f} R {t['low_recall']:.2f} "
          f"| detector t={t['detector']['threshold']} P {t['detector']['precision']:.2f} R {t['detector']['recall']:.2f} F1 {t['detector']['f1']:.2f}")
