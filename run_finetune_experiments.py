"""Step 4: stack the fine-tuned transformer with context features; score test once.

Inputs (all saved earlier, nothing is retrained here except TF-IDF folds and the stackers):
  results/finetune/predictions/fold{0..4}.npz   transformer out-of-fold (train + validation) and test predictions
  results/context/predictions/step3.npz         earlier B, E, G_hgb predictions (same split, same rows)
  data/context/review_context.csv               numeric reviewer / vintage statistics (no identifiers)

Protocol:
  * stacked training data are out-of-fold predictions (GroupKFold(5) by wine over train + validation;
    the same folds for the transformer and the TF-IDF Ridge);
  * stacker hyperparameters (HGB learning rate, leaves, reviewer pseudo-count k) are chosen by fitting on
    the train rows and scoring the validation rows; the chosen stacker is refit on train + validation and
    scores test once; test text predictions are the mean of the 5 fold models;
  * one evaluation function (run_context_experiments.evaluate_row) and the same 1000 wine-bootstrap draws
    as the earlier rows, so differences against B and E are paired.

  python run_finetune_experiments.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

import run_context_experiments as rce
from evaluation import band_metrics, bootstrap_draws, interval, low_pr_auc, to_bands
from wine_experiments import StudyConfig, make_study_features, training_weights

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from context_features import K_GRID, reviewer_features  # noqa: E402

SEED = 42
FOLDS = 5
TFIDF_ALPHA = 3.0          # B's validation-chosen Ridge alpha (results/context/choices_step3.json)
CLASS_POWER = 0.5          # square-root inverse-frequency class weights
HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=leaves) for lr in (0.05, 0.1) for leaves in (15, 31)]
FEATURES = {
    "H": ("transformer",),
    "I": ("transformer", "reviewer"),
    "J": ("transformer", "reviewer", "wine_display"),
    "K": ("transformer", "tfidf", "reviewer", "wine_display"),
}
ABOUT = {
    "B": "text only: word+char TF-IDF; Ridge / LogReg (earlier row)",
    "E": "TF-IDF + reviewer features; Ridge / LogReg (earlier row)",
    "G_hgb": "TF-IDF OOF + reviewer + vintage-constant wine features; HGB (earlier row)",
    "H": "fine-tuned distilroberta-base, text only (mean of 5 fold models); classes: HGB on [transformer prediction]",
    "I": "HGB on [OOF transformer prediction, reviewer user_mean, log count, new-reviewer flag]",
    "J": "I + vintage-constant wine features (displayed average, log count)",
    "K": "J + OOF TF-IDF Ridge prediction",
}
OUT = Path("results/finetune")
R2_ALARM = 0.6


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def transformer_predictions(data):
    """Out-of-fold prediction for every train/validation row, mean of fold models for test."""
    n = len(data["ratings"])
    oof, test_preds, folds = np.full(n, np.nan), [], []
    for k in range(FOLDS):
        z = np.load(OUT / "predictions" / f"fold{k}.npz")
        oof[z["held_rows"]] = z["held_prediction"]
        test_preds.append(z["test_prediction"])
        folds.append(z["held_rows"])
        assert np.array_equal(z["test_rows"], data["phases"]["test"][1])
    return oof, np.mean(test_preds, axis=0), folds


def check_folds(data, folds):
    development = data["phases"]["test"][0]
    held = np.concatenate(folds)
    report = {"held_out_rows": int(len(held)), "unique": int(len(np.unique(held))),
              "covers_train_plus_validation_exactly_once": bool(np.array_equal(np.sort(held), development)),
              "wines_shared_between_fold_train_and_held_out": 0}
    for rows in folds:
        fit = np.setdiff1d(development, rows)
        report["wines_shared_between_fold_train_and_held_out"] += len(set(data["wines"][fit]) & set(data["wines"][rows]))
    # The transformer and TF-IDF folds must be the same partition.
    again = [development[h] for _, h in GroupKFold(n_splits=FOLDS).split(development, groups=data["wine_groups"][development])]
    report["tfidf_folds_identical_to_transformer_folds"] = all(np.array_equal(np.sort(a), np.sort(b)) for a, b in zip(again, folds))
    assert report["covers_train_plus_validation_exactly_once"] and report["wines_shared_between_fold_train_and_held_out"] == 0
    assert report["tfidf_folds_identical_to_transformer_folds"]
    return report


def tfidf_predictions(data, folds):
    """OOF TF-IDF Ridge over train + validation with the transformer's folds; test = mean of fold models."""
    development, test_rows = data["phases"]["test"]
    oof, tests = np.full(len(data["ratings"]), np.nan), []
    for k, held in enumerate(folds):
        fit = np.setdiff1d(development, held)
        vec = make_study_features("word_char", StudyConfig(seed=SEED))
        x_fit = vec.fit_transform(data["texts"][fit])
        model = rce.regressor(TFIDF_ALPHA).fit(x_fit, data["ratings"][fit])
        oof[held] = model.predict(vec.transform(data["texts"][held]))
        tests.append(model.predict(vec.transform(data["texts"][test_rows])))
        log(f"TF-IDF fold {k} done")
    return oof, np.mean(tests, axis=0)


def stack_matrix(data, rows, groups, k, text):
    """text: dict name -> full-length prediction array (OOF for train/val rows, fold-mean for test rows)."""
    columns = [text["transformer"][rows]]
    if "tfidf" in groups:
        columns.append(text["tfidf"][rows])
    context = [g for g in groups if g in ("reviewer", "wine_display")]
    if context:
        columns.append(rce.numeric(data, rows, tuple(context), k))
    return np.column_stack(columns)


def fit_stacker(task, x, y, config):
    common = dict(max_iter=300, l2_regularization=1.0, early_stopping=False, random_state=SEED,
                  learning_rate=config["learning_rate"], max_leaf_nodes=config["max_leaf_nodes"])
    if task == "regression":
        return HistGradientBoostingRegressor(**common).fit(x, y)
    bands = to_bands(y)
    return HistGradientBoostingClassifier(**common).fit(x, bands, sample_weight=training_weights(bands, CLASS_POWER))


def predict_stacker(task, model, x):
    if task == "regression":
        return np.clip(model.predict(x), 1, 5), None
    return model.predict(x), model.predict_proba(x)


def r2(truth, prediction):
    return float(1 - ((truth - prediction) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())


def tune_and_test(data, text):
    train_rows = data["phases"]["validation"][0]
    val_rows = data["phases"]["validation"][1]
    dev_rows, test_rows = data["phases"]["test"]
    y = data["ratings"]
    choices, val_out, test_out, tuning_log = {}, {}, {}, []
    for name, groups in FEATURES.items():
        ks = K_GRID if "reviewer" in groups else (None,)
        for task in ("regression", "classification"):
            best = None
            for k in ks:
                xf, xv = stack_matrix(data, train_rows, groups, k, text), stack_matrix(data, val_rows, groups, k, text)
                for g, config in enumerate(HGB_GRID):
                    model = fit_stacker(task, xf, y[train_rows], config)
                    pred, proba = predict_stacker(task, model, xv)
                    score = r2(y[val_rows], pred) if task == "regression" else band_metrics(to_bands(y[val_rows]), pred)["macro_f1"]
                    tuning_log.append({"experiment": name, "task": task, "k": k, **config,
                                       "score_name": "r2" if task == "regression" else "macro_f1", "validation_score": score})
                    if best is None or score > best[0]:
                        best = (score, {"k": k, **config}, pred, proba)
            choices.setdefault(name, {})[task] = best[1]
            val_out[(name, task)] = (best[2], best[3])
            log(f"{name} {task}: chosen {best[1]} validation {'R2' if task == 'regression' else 'macro F1'} {best[0]:.4f}")
            # Refit on train + validation (OOF features), score test once.
            c = best[1]
            model = fit_stacker(task, stack_matrix(data, dev_rows, groups, c["k"], text), y[dev_rows], c)
            test_out[(name, task)] = predict_stacker(task, model, stack_matrix(data, test_rows, groups, c["k"], text))
    return choices, val_out, test_out, pd.DataFrame(tuning_log)


def shuffle_check(data, text, choices):
    """Validation: permute the transformer prediction within each wine; the stacker should lose R²."""
    train_rows, val_rows = data["phases"]["validation"]
    y = data["ratings"]
    rng = np.random.default_rng(SEED)
    wines = data["wines"][val_rows]
    shuffled = dict(text)
    permuted = text["transformer"].copy()
    permuted[val_rows] = rce.permute_within(text["transformer"][val_rows][:, None], wines, rng)[:, 0]
    shuffled["transformer"] = permuted
    records = []
    for name, groups in FEATURES.items():
        if name == "H":      # H has no stacker on the regression side: nothing to check
            continue
        c = choices[name]["regression"]
        model = fit_stacker("regression", stack_matrix(data, train_rows, groups, c["k"], text), y[train_rows], c)
        base = r2(y[val_rows], predict_stacker("regression", model, stack_matrix(data, val_rows, groups, c["k"], text))[0])
        perm = r2(y[val_rows], predict_stacker("regression", model, stack_matrix(data, val_rows, groups, c["k"], shuffled))[0])
        records.append({"experiment": name, "validation_r2": base, "validation_r2_transformer_shuffled_within_wine": perm,
                        "drop": base - perm, "dropped": bool(base - perm > 0.01)})
        log(f"shuffle check {name}: R2 {base:.4f} -> {perm:.4f}")
    return pd.DataFrame(records)


def rows_for(name, phase, earlier, val_out, test_out, eval_rows):
    """(regression prediction, classifier bands, classifier low score) for one experiment."""
    if name in ("B", "E", "G_hgb"):
        r = earlier[phase][name]
        return r["regression_pred"], r["classification_pred"].astype(int), r["classification_proba"][:, 0]
    out = val_out if phase == "validation" else test_out
    reg = out[(name, "regression")][0]
    bands, proba = out[(name, "classification")]
    return reg, np.asarray(bands, dtype=int), proba[:, 0]


def low_class(truth, prediction, draws):
    """Low-class metrics from the predicted rating: band cut at 3 and PR-AUC with -prediction as score."""
    true_low, pred_low, score = to_bands(truth) == 0, to_bands(prediction) == 0, -prediction

    def metrics(index):
        t, p = true_low[index], pred_low[index]
        tp = (t & p).sum()
        precision = tp / p.sum() if p.sum() else 0.0
        recall = tp / t.sum() if t.sum() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"low_precision": precision, "low_recall": recall, "low_f1": f1,
                "low_pr_auc": low_pr_auc(to_bands(truth[index]), score[index])}
    point = metrics(np.arange(len(truth)))
    samples = {k: [] for k in point}
    for index in draws:
        for k, v in metrics(index).items():
            samples[k].append(v)
    return {k: {"point": float(v), "ci_low": interval(samples[k])["low"], "ci_high": interval(samples[k])["high"]}
            for k, v in point.items()}


def build_table(data, earlier, val_out, test_out, choices):
    tables, scored_by_phase = [], {}
    for phase in ("validation", "test"):
        eval_rows = data["phases"][phase][1]
        truth = data["ratings"][eval_rows]
        draws = bootstrap_draws(data["wines"][eval_rows], rce.BOOTSTRAP, seed=SEED)
        scored = {}
        for name in ("B", "E", "G_hgb", *FEATURES):
            reg, bands, low = rows_for(name, phase, earlier, val_out, test_out, eval_rows)
            scored[name] = rce.evaluate_row(truth, reg, bands, low, draws)
            scored[name]["cut"] = band_metrics(to_bands(truth), to_bands(reg), low_score=-reg)
            scored[name]["cut_samples"] = np.asarray([band_metrics(to_bands(truth[i]), to_bands(reg[i]))["macro_f1"] for i in draws])
        scored_by_phase[phase] = (scored, draws, truth)
        records = []
        for name, s in scored.items():
            reg, clf, smp, cut = s["regression"], s["classification"], s["samples"], s["cut"]
            rec = {"experiment": name, "phase": phase, "description": ABOUT[name],
                   "chosen_regression": json.dumps(choices.get(name, {}).get("regression", "earlier task")),
                   "chosen_classification": json.dumps(choices.get(name, {}).get("classification", "earlier task")),
                   "mae": reg["mae"], **_ci("mae", smp["mae"]), "rmse": reg["rmse"], "r2": reg["r2"], **_ci("r2", smp["r2"]),
                   "spearman": reg["spearman"]}
            for band in ("low", "medium", "high"):
                rec[f"mae_{band}"] = reg["mae_by_band"][band]["mae"]
                rec[f"n_{band}"] = reg["mae_by_band"][band]["support"]
            rec.update({"cut_macro_f1": cut["macro_f1"], **_ci("cut_macro_f1", s["cut_samples"]),
                        "cut_low_f1": cut["per_class"]["low"]["f1"], "cut_low_pr_auc": cut["low_pr_auc"],
                        "clf_accuracy": clf["accuracy"], "clf_macro_f1": clf["macro_f1"], **_ci("clf_macro_f1", smp["macro_f1"])})
            for band, pc in clf["per_class"].items():
                for metric in ("precision", "recall", "f1"):
                    rec[f"clf_{band}_{metric}"] = pc[metric]
            rec["clf_confusion_matrix_rows_true_low_med_high"] = json.dumps(clf["confusion_matrix"])
            for ref in ("B", "E"):
                for metric, key, ref_samples, own in (("mae", "mae", scored[ref]["samples"]["mae"], smp["mae"]),
                                                      ("r2", "r2", scored[ref]["samples"]["r2"], smp["r2"]),
                                                      ("clf_macro_f1", "macro_f1", scored[ref]["samples"]["macro_f1"], smp["macro_f1"])):
                    point = rec[metric] - (scored[ref]["regression"][key] if key != "macro_f1" else scored[ref]["classification"]["macro_f1"])
                    ci = interval(own - ref_samples)
                    rec[f"{metric}_minus_{ref}"] = point
                    rec[f"{metric}_minus_{ref}_ci_low"] = ci["low"]
                    rec[f"{metric}_minus_{ref}_ci_high"] = ci["high"]
            records.append(rec)
        tables.append(pd.DataFrame(records))
    return tables, scored_by_phase


def _ci(name, samples):
    ci = interval(samples)
    return {f"{name}_ci_low": ci["low"], f"{name}_ci_high": ci["high"]}


def plot_models(test_table, low_report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = ["B", "E", "G_hgb", "H", "I", "J", "K"]
    t = test_table.set_index("experiment").loc[order]
    ink, muted = "#191919", "#666666"
    colors = ["#9c9c9c" if n in ("B", "E", "G_hgb") else "#257de0" for n in order]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(order))
    for ax, value, low, high, title in (
            (axes[0], t["r2"], t["r2_ci_low"], t["r2_ci_high"], "Test R² (95% wine-bootstrap CI)"),
            (axes[1], t["cut_low_f1"], None, None, "Test low-class F1 (bands from predicted rating)")):
        ax.bar(x, value, color=colors, width=0.6)
        if low is not None:
            ax.errorbar(x, value, yerr=np.vstack([value - low, high - value]), fmt="none", ecolor=ink, elinewidth=1, capsize=3)
        ax.set_xticks(x, order)
        ax.set_title(title)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.axhline(0, color=muted, lw=1)
    with_ci = [i for i, n in enumerate(order) if n in low_report]
    lows = [low_report[order[i]]["low_f1"] for i in with_ci]
    errs = np.array([[l["point"] - l["ci_low"], l["ci_high"] - l["point"]] for l in lows]).T
    axes[1].errorbar(x[with_ci], t["cut_low_f1"].to_numpy()[with_ci], yerr=errs, fmt="none", ecolor=ink,
                     elinewidth=1, capsize=3)
    fig.text(0.5, 0.01, "grey = earlier TF-IDF rows, blue = transformer rows; low-class CIs where computed (B, E, H, J)",
             ha="center", color=muted, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown_table(frame):
    head = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def error_analysis(data, test_rows, h_pred, path):
    ctx = data["ctx"].iloc[test_rows]
    truth = data["ratings"][test_rows]
    um = reviewer_features(ctx["user_ratings_count"], ctx["user_ratings_sum"], ctx["rating"], data["mu"], 5)
    error = h_pred - truth
    frame = pd.DataFrame({"rating": truth, "H_prediction": np.round(h_pred, 2), "error": np.round(error, 2),
                          "reviewer_usual_score": np.round(um["user_mean"], 2),
                          "reviewer_other_ratings": um["n_other"].astype(int),
                          "words": [len(t.split()) for t in data["texts"][test_rows]],
                          "text": [t[:280].replace("|", "/") + ("…" if len(t) > 280 else "") for t in data["texts"][test_rows]]})
    worst = frame.reindex(frame["error"].abs().sort_values(ascending=False).index).head(30)
    low = frame[frame["rating"] < 3].sort_values("error", ascending=False).head(20)
    lines = ["# Error analysis: transformer text-only model (H), test set", "",
             "Reviewer fields are numbers only (leave-one-out usual score, k = 5, and number of other ratings).", "",
             "## 30 largest absolute errors", "", markdown_table(worst), "",
             "## 20 low-rated reviews (< 3) that H misses most badly", "", markdown_table(low), ""]
    path.write_text("\n".join(lines) + "\n")
    summary = {"worst30_mean_words": float(worst["words"].mean()), "all_test_mean_words": float(frame["words"].mean()),
               "worst30_share_rating_below_3": float((worst["rating"] < 3).mean()),
               "worst30_share_overpredicted": float((worst["error"] > 0).mean()),
               "low20_mean_prediction": float(low["H_prediction"].mean()),
               "low20_mean_reviewer_usual_score": float(low["reviewer_usual_score"].mean()),
               "test_mean_reviewer_usual_score": float(frame["reviewer_usual_score"].mean())}
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = rce.load(Path("data/wine_reviews_flat.jsonl"), Path("data/context/review_context.csv"))
    split_wines = {s: set(data["wines"][data["split"] == s]) for s in ("train", "validation", "test")}
    assert not (split_wines["train"] & split_wines["validation"] or split_wines["train"] & split_wines["test"]
                or split_wines["validation"] & split_wines["test"]), "wine in two splits"

    oof, test_mean, folds = transformer_predictions(data)
    fold_report = check_folds(data, folds)
    log(f"fold check: {fold_report}")
    transformer = oof.copy()
    transformer[data["phases"]["test"][1]] = test_mean
    tfidf_oof, tfidf_test = tfidf_predictions(data, folds)
    tfidf = tfidf_oof.copy()
    tfidf[data["phases"]["test"][1]] = tfidf_test
    text = {"transformer": transformer, "tfidf": tfidf}

    choices, val_out, test_out, tuning = tune_and_test(data, text)
    tuning.to_csv(OUT / "stacking_tuning_log.csv", index=False)
    (OUT / "stacking_choices.json").write_text(json.dumps(choices, indent=2) + "\n")
    # H's regression prediction is the transformer itself (OOF on validation, fold mean on test).
    val_out[("H", "regression")] = (transformer[data["phases"]["validation"][1]], None)
    test_out[("H", "regression")] = (transformer[data["phases"]["test"][1]], None)
    choices["H"]["regression"] = "transformer output (no stacker)"

    shuffle = shuffle_check(data, text, choices)
    shuffle.to_csv(OUT / "shuffle_within_wine_check.csv", index=False)

    earlier = {phase: rce.load_rows(Path("results/context"), phase)[0] for phase in ("validation", "test")}
    for phase in ("validation", "test"):
        assert np.array_equal(rce.load_rows(Path("results/context"), phase)[1], data["phases"][phase][1])
    (val_table, test_table), scored = build_table(data, earlier, val_out, test_out, choices)
    alarm = test_table[test_table["r2"] > R2_ALARM]
    if len(alarm):
        raise RuntimeError(f"R² above {R2_ALARM} for {list(alarm.experiment)}: run the leakage checks before reporting")
    val_table.to_csv(OUT / "validation_results.csv", index=False)
    test_table.to_csv(Path("results/finetune_results.csv"), index=False)

    test_scored, draws, truth = scored["test"]
    test_rows = data["phases"]["test"][1]
    low_report = {}
    for name in ("B", "E", "H", "J"):
        reg = rows_for(name, "test", earlier, val_out, test_out, test_rows)[0]
        low_report[name] = low_class(truth, reg, draws)
    counts = {s: {"reviews": int((data["split"] == s).sum()), "low": int((data["bands"][data["split"] == s] == 0).sum())}
              for s in ("train", "validation", "test")}
    (OUT / "low_class_report.json").write_text(json.dumps({"counts_per_split": counts, "test_low_class": low_report}, indent=2) + "\n")
    plot_models(test_table, low_report, OUT / "model_comparison.png")
    errors = error_analysis(data, test_rows, transformer[test_rows], OUT / "error_analysis.md")
    (OUT / "checks.json").write_text(json.dumps({"folds": fold_report, "error_analysis": errors}, indent=2) + "\n")

    cols = ["experiment", "mae", "rmse", "r2", "r2_ci_low", "r2_ci_high", "spearman", "cut_macro_f1", "clf_macro_f1",
            "cut_low_f1", "clf_low_f1", "r2_minus_B", "r2_minus_B_ci_low", "r2_minus_B_ci_high",
            "r2_minus_E", "r2_minus_E_ci_low", "r2_minus_E_ci_high"]
    print(val_table[cols].round(4).to_string(index=False))
    print(test_table[cols].round(4).to_string(index=False))
    print(shuffle.round(4).to_string(index=False))
    print(json.dumps({"counts": counts, "low": low_report, "errors": errors}, indent=2))


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
