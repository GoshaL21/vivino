"""Reviewer and wine context features vs text only (experiments A-G, HGB stack, deviation target).

Protocol (official 72,534-review dataset, existing wine-level split, seed 42):
  * validation phase: fit on train, score validation; every choice (alpha, C, k, HGB settings) is made here;
  * test phase: refit the chosen configuration on train + validation, score test once
    (same protocol as run_evaluation.py). mu, the prior of every leave-one-out feature, is the
    train-split mean in both phases.
  * one evaluation function (`evaluate_row`) scores every row; 95% CIs from 1000 bootstrap
    resamples of wines, the same draws for every row (paired).

  python run_context_experiments.py step3      # A-G and the HGB stack
  python run_context_experiments.py step4      # deviation target y - user_mean
  python run_context_experiments.py report     # CSVs, markdown, plot
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from evaluation import band_metrics, bootstrap_draws, interval, rating_metrics, to_bands
from wine_experiments import StudyConfig, WeightedLinearClassifier, WeightedRatingRegressor, make_study_features, training_weights
from wine_training import load_reviews, split_reviews

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from context_features import K_GRID, column_names, context_matrix, reviewer_features, train_mean  # noqa: E402

SEED = 42
ALPHAS = (1.0, 3.0, 10.0, 30.0)
CS = (0.3, 1.0, 3.0)
CLASS_POWER = 0.5          # "softer" class weights of the current best classifier
HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=leaves) for lr in (0.05, 0.1) for leaves in (15, 31)]
BOOTSTRAP = 1000
HGB_GROUPS = ("reviewer", "wine_display")
EXPERIMENTS = {
    "A": dict(text=False, groups=(), about="Dummy: train mean / majority class"),
    "B": dict(text=True, groups=(), about="text only: word+char TF-IDF; Ridge / LogReg (soft class weights)"),
    "C": dict(text=False, groups=("reviewer",), about="reviewer features only"),
    "D": dict(text=False, groups=("wine",), about="wine features only (metadata)"),
    "E": dict(text=True, groups=("reviewer",), about="text + reviewer"),
    "F": dict(text=True, groups=("wine",), about="text + wine"),
    "G": dict(text=True, groups=("reviewer", "wine"), about="text + reviewer + wine"),
}
PAIRS = [("B", "E"), ("B", "F"), ("B", "G"), ("E", "G"), ("B", "G_hgb"), ("G", "G_hgb"), ("E", "H")]
BUCKETS = ((0, 1, "<=1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 99, "20-99"), (100, np.inf, "100+"))


# ---------------------------------------------------------------- data

def load(flat, context_csv):
    reviews = load_reviews(flat)
    splits, wine_groups = split_reviews(reviews, SEED)
    ctx = pd.read_csv(context_csv)
    ratings = np.asarray([r.rating for r in reviews])
    wines = np.asarray([r.wine_id for r in reviews])
    if not (np.array_equal(ctx["row"], np.arange(len(reviews))) and np.array_equal(ctx["wine_id"], wines)
            and np.allclose(ctx["target"], ratings) and np.allclose(ctx["rating"], ratings)):
        raise RuntimeError("Context file is not aligned with the official dataset; rerun join_context.py")
    split = np.empty(len(reviews), dtype=object)
    for name, idx in splits.items():
        split[idx] = name
    if not np.array_equal(ctx["split"].to_numpy(dtype=object), split):
        raise RuntimeError("Context file split differs from split_reviews(seed=42)")
    texts = np.asarray([r.text for r in reviews], dtype=object)
    mu = train_mean(ratings, split)
    phases = {"validation": (splits["train"], splits["validation"]),
              "test": (np.sort(np.concatenate([splits["train"], splits["validation"]])), splits["test"])}
    return dict(ctx=ctx, ratings=ratings, bands=to_bands(ratings), wines=wines, wine_groups=wine_groups,
                texts=texts, mu=mu, phases=phases, split=split)


def numeric(data, rows, groups, k):
    return context_matrix(data["ctx"].iloc[rows], data["mu"], k if k else 5, groups)


def design(text_fit, text_eval, num_fit, num_eval):
    """Sparse TF-IDF and/or standardized numeric columns, horizontally stacked."""
    if num_fit is None:
        return text_fit, text_eval
    scaler = StandardScaler().fit(num_fit)
    nf, ne = scaler.transform(num_fit), scaler.transform(num_eval)
    if text_fit is None:
        return nf, ne
    return (sparse.hstack([text_fit, sparse.csr_matrix(nf)], format="csr"),
            sparse.hstack([text_eval, sparse.csr_matrix(ne)], format="csr"))


# ---------------------------------------------------------------- models

def regressor(alpha):
    return WeightedRatingRegressor(alpha=alpha, power=0.0)   # Ridge (lsqr), predictions clipped to [1, 5]


def classifier(C):
    return WeightedLinearClassifier(C=C, power=CLASS_POWER, kind="logreg", seed=SEED)


def fit_predict(task, model, x_fit, y_fit, x_eval):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x_fit, y_fit)
    if task == "regression":
        return model.predict(x_eval), None, model
    proba = model.predict_proba(x_eval)
    return model.predict(x_eval), proba, model


# ---------------------------------------------------------------- shared evaluation

def evaluate_row(truth, regression_prediction, band_prediction, low_score, draws, wines=None):
    """The single evaluation used by every experiment row.

    Regression: MAE, RMSE, R², Spearman, per-band MAE and support (bands fixed at 3 and 4),
    plus the band metrics obtained by cutting the predicted rating at 3 and 4.
    Classification: accuracy, macro F1, per-class P/R/F1, confusion matrix.
    Bootstrap (wines resampled, shared draws): MAE, R², macro F1.
    """
    truth = np.asarray(truth, dtype=float)
    reg = rating_metrics(truth, regression_prediction)
    true_bands = to_bands(truth)
    clf = band_metrics(true_bands, band_prediction, low_score)
    clf["accuracy"] = float(np.trace(np.asarray(clf["confusion_matrix"])) / len(truth))
    samples = {"mae": [], "r2": [], "macro_f1": []}
    for index in draws:
        t, p = truth[index], regression_prediction[index]
        samples["mae"].append(np.abs(t - p).mean())
        samples["r2"].append(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())
        samples["macro_f1"].append(band_metrics(true_bands[index], np.asarray(band_prediction)[index])["macro_f1"])
    samples = {k: np.asarray(v) for k, v in samples.items()}
    return {"regression": reg, "classification": clf, "samples": samples}


# ---------------------------------------------------------------- step 3

def run_phase(data, phase, choices, log):
    """Validation phase: grid over every configuration, keep all scores. Test phase: chosen ones only."""
    fit_rows, eval_rows = data["phases"][phase]
    y_fit, b_fit = data["ratings"][fit_rows], data["bands"][fit_rows]
    y_eval, b_eval = data["ratings"][eval_rows], data["bands"][eval_rows]
    start = time.perf_counter()
    vectorizer = make_study_features("word_char", StudyConfig(seed=SEED))
    t_fit = vectorizer.fit_transform(data["texts"][fit_rows])
    t_eval = vectorizer.transform(data["texts"][eval_rows])
    print(f"[{phase}] text features {t_fit.shape} in {time.perf_counter() - start:.0f}s", flush=True)

    out = {}
    for name, spec in EXPERIMENTS.items():
        for task in ("regression", "classification"):
            if name == "A":
                model = DummyRegressor(strategy="mean") if task == "regression" else DummyClassifier(strategy="most_frequent")
                x = np.zeros((len(fit_rows), 1)), np.zeros((len(eval_rows), 1))
                pred, proba, _ = fit_predict(task, model, x[0], y_fit if task == "regression" else b_fit, x[1])
                out[(name, task)] = dict(pred=pred, proba=proba, config={})
                continue
            ks = K_GRID if "reviewer" in spec["groups"] else (None,)
            params = ALPHAS if task == "regression" else CS
            grid = [(k, p) for k in ks for p in params]
            if phase == "test":
                c = choices[name][task]
                grid = [(c["k"], c["alpha" if task == "regression" else "C"])]
            best = None
            for k, p in grid:
                t0 = time.perf_counter()
                nf = numeric(data, fit_rows, spec["groups"], k) if spec["groups"] else None
                ne = numeric(data, eval_rows, spec["groups"], k) if spec["groups"] else None
                xf, xe = design(t_fit if spec["text"] else None, t_eval if spec["text"] else None, nf, ne)
                model = regressor(p) if task == "regression" else classifier(p)
                pred, proba, _ = fit_predict(task, model, xf, y_fit if task == "regression" else b_fit, xe)
                if task == "regression":
                    score = 1 - ((y_eval - pred) ** 2).sum() / ((y_eval - y_eval.mean()) ** 2).sum()
                else:
                    score = band_metrics(b_eval, pred)["macro_f1"]
                key = "alpha" if task == "regression" else "C"
                config = {"k": k, key: p}
                log.append(dict(phase=phase, experiment=name, task=task, **config,
                                score_name="r2" if task == "regression" else "macro_f1", score=float(score),
                                seconds=round(time.perf_counter() - t0, 1)))
                print(f"[{phase}] {name} {task} {config}: {log[-1]['score_name']}={score:.4f} "
                      f"({log[-1]['seconds']}s)", flush=True)
                if best is None or score > best[0]:
                    best = (score, dict(pred=pred, proba=proba, config=config))
            out[(name, task)] = best[1]
    if phase == "validation":
        choices.update({name: {task: out[(name, task)]["config"] for task in ("regression", "classification")}
                        for name in EXPERIMENTS})

    # HGB stack for G: [out-of-fold text prediction, numeric features].
    b_reg, b_clf = choices["B"]["regression"]["alpha"], choices["B"]["classification"]["C"]
    oof_reg, oof_proba = np.zeros(len(fit_rows)), np.zeros((len(fit_rows), 3))
    # Groups = wines (joined when they share an identical review text), as in the official split.
    folds = GroupKFold(n_splits=5).split(fit_rows, groups=data["wine_groups"][fit_rows])
    for f, (inner_fit, inner_held) in enumerate(folds):
        t0 = time.perf_counter()
        vec = make_study_features("word_char", StudyConfig(seed=SEED))
        xa = vec.fit_transform(data["texts"][fit_rows[inner_fit]])
        xb = vec.transform(data["texts"][fit_rows[inner_held]])
        oof_reg[inner_held] = fit_predict("regression", regressor(b_reg), xa, y_fit[inner_fit], xb)[0]
        oof_proba[inner_held] = fit_predict("classification", classifier(b_clf), xa, b_fit[inner_fit], xb)[1]
        print(f"[{phase}] OOF fold {f}: {time.perf_counter() - t0:.0f}s", flush=True)
    eval_reg, eval_proba = out[("B", "regression")]["pred"], out[("B", "classification")]["proba"]
    for task in ("regression", "classification"):
        grid = [(k, g) for k in K_GRID for g in range(len(HGB_GRID))]
        if phase == "test":
            c = choices["G_hgb"][task]
            grid = [(c["k"], c["hgb"])]
        best = None
        for k, g in grid:
            # Vintage-constant wine features: the LOO ones are decodable by trees (see leakcheck).
            nf = numeric(data, fit_rows, HGB_GROUPS, k)
            ne = numeric(data, eval_rows, HGB_GROUPS, k)
            stacked_fit = oof_reg[:, None] if task == "regression" else oof_proba
            stacked_eval = eval_reg[:, None] if task == "regression" else eval_proba
            xf, xe = np.hstack([stacked_fit, nf]), np.hstack([stacked_eval, ne])
            common = dict(max_iter=300, l2_regularization=1.0, early_stopping=False, random_state=SEED, **HGB_GRID[g])
            if task == "regression":
                model = HistGradientBoostingRegressor(loss="squared_error", **common).fit(xf, y_fit)
                pred, proba = np.clip(model.predict(xe), 1, 5), None
                score = 1 - ((y_eval - pred) ** 2).sum() / ((y_eval - y_eval.mean()) ** 2).sum()
            else:
                model = HistGradientBoostingClassifier(**common).fit(xf, b_fit, sample_weight=training_weights(b_fit, CLASS_POWER))
                pred, proba = model.predict(xe), model.predict_proba(xe)
                score = band_metrics(b_eval, pred)["macro_f1"]
            config = {"k": k, "hgb": g, **HGB_GRID[g]}
            log.append(dict(phase=phase, experiment="G_hgb", task=task, **config,
                            score_name="r2" if task == "regression" else "macro_f1", score=float(score)))
            print(f"[{phase}] G_hgb {task} {config}: {score:.4f}", flush=True)
            if best is None or score > best[0]:
                best = (score, dict(pred=pred, proba=proba, config=config))
        out[("G_hgb", task)] = best[1]
    if phase == "validation":
        choices["G_hgb"] = {task: out[("G_hgb", task)]["config"] for task in ("regression", "classification")}
    return out


def save_predictions(path, data, results):
    saved = {}
    for phase, out in results.items():
        _, eval_rows = data["phases"][phase]
        saved[f"{phase}__rows"] = eval_rows
        for (name, task), r in out.items():
            saved[f"{phase}__{name}__{task}__pred"] = np.asarray(r["pred"], dtype=float)
            if r["proba"] is not None:
                saved[f"{phase}__{name}__{task}__proba"] = np.asarray(r["proba"], dtype=float)
    np.savez_compressed(path, **saved)


def step3(data, out_dir):
    log, choices, results = [], {}, {}
    for phase in ("validation", "test"):
        results[phase] = run_phase(data, phase, choices, log)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    save_predictions(out_dir / "predictions" / "step3.npz", data, results)
    (out_dir / "choices_step3.json").write_text(json.dumps(choices, indent=2) + "\n")
    pd.DataFrame(log).to_csv(out_dir / "tuning_log.csv", index=False)


# ---------------------------------------------------------------- step 4

def step4(data, out_dir):
    """Predict the deviation y - user_mean from text; add user_mean back; clip to [1, 5]."""
    log, results, choice = [], {}, None
    for phase in ("validation", "test"):
        fit_rows, eval_rows = data["phases"][phase]
        y_fit, y_eval = data["ratings"][fit_rows], data["ratings"][eval_rows]
        vec = make_study_features("word_char", StudyConfig(seed=SEED))
        t_fit = vec.fit_transform(data["texts"][fit_rows])
        t_eval = vec.transform(data["texts"][eval_rows])
        grid = [(k, a) for k in K_GRID for a in ALPHAS] if phase == "validation" else [(choice["k"], choice["alpha"])]
        best = None
        for k, alpha in grid:
            um_fit = numeric(data, fit_rows, ("reviewer",), k)[:, 0]
            um_eval = numeric(data, eval_rows, ("reviewer",), k)[:, 0]
            model = Ridge(alpha=alpha, solver="lsqr", tol=1e-4, max_iter=5000).fit(t_fit, y_fit - um_fit)
            pred = np.clip(um_eval + model.predict(t_eval), 1, 5)
            score = 1 - ((y_eval - pred) ** 2).sum() / ((y_eval - y_eval.mean()) ** 2).sum()
            log.append(dict(phase=phase, experiment="H", task="regression", k=k, alpha=alpha, score_name="r2", score=float(score)))
            print(f"[{phase}] H k={k} alpha={alpha}: r2={score:.4f}", flush=True)
            if best is None or score > best[0]:
                best = (score, dict(pred=pred, proba=None, config={"k": k, "alpha": alpha}))
        results[phase] = {("H", "regression"): best[1]}
        choice = choice or best[1]["config"]
    save_predictions(out_dir / "predictions" / "step4.npz", data, results)
    (out_dir / "choices_step4.json").write_text(json.dumps({"H": {"regression": choice}}, indent=2) + "\n")
    pd.DataFrame(log).to_csv(out_dir / "tuning_log_step4.csv", index=False)


# ---------------------------------------------------------------- leakage check

def permute_within(matrix, groups, rng):
    """Shuffle rows of `matrix` inside each group: keeps group-level information, breaks row coupling."""
    out = matrix.copy()
    order = np.argsort(groups, kind="stable")
    sorted_groups = groups[order]
    bounds = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        members = order[a:b]
        out[members] = matrix[rng.permutation(members)]
    return out


def leakcheck(data, out_dir):
    """Validation only. R² with features as built vs. permuted within vintage / within reviewer.

    Reviewer proxy = identical (ratings_count, ratings_sum) pair, held in memory only.
    A model that decodes the target from leave-one-out offsets loses most of its R² when the
    offsets are shuffled inside their group; a model using only group-level information does not.
    """
    fit_rows, eval_rows = data["phases"]["validation"]
    y_fit, y_eval = data["ratings"][fit_rows], data["ratings"][eval_rows]
    ctx = data["ctx"].iloc[eval_rows]
    vintage = ctx["vintage_id"].to_numpy()
    reviewer = pd.factorize(pd.Series(list(zip(ctx["user_ratings_count"], ctx["user_ratings_sum"]))))[0]
    choices = json.loads((out_dir / "choices_step3.json").read_text())
    k = choices["G"]["regression"]["k"]
    r2 = lambda p: float(1 - ((y_eval - p) ** 2).sum() / ((y_eval - y_eval.mean()) ** 2).sum())
    rng = np.random.default_rng(SEED)
    vec = make_study_features("word_char", StudyConfig(seed=SEED))
    t_fit, t_eval = vec.fit_transform(data["texts"][fit_rows]), vec.transform(data["texts"][eval_rows])
    cases = [
        ("Ridge, wine LOO only (D)", False, ("wine",), "ridge"),
        ("HGB, wine LOO only", False, ("wine",), "hgb"),
        ("HGB, wine vintage-constant only", False, ("wine_display",), "hgb"),
        ("Ridge, reviewer only (C)", False, ("reviewer",), "ridge"),
        ("HGB, reviewer only", False, ("reviewer",), "hgb"),
        ("Ridge, text + wine LOO (F)", True, ("wine",), "ridge"),
        ("Ridge, text + reviewer + wine LOO (G)", True, ("reviewer", "wine"), "ridge"),
    ]
    records = []
    for name, text, groups, kind in cases:
        nf, ne = numeric(data, fit_rows, groups, k), numeric(data, eval_rows, groups, k)
        cols = column_names(groups)
        wine_cols = [i for i, c in enumerate(cols) if c.startswith("wine")]
        user_cols = [i for i, c in enumerate(cols) if not c.startswith("wine")]
        variants = {"as built": ne}
        if wine_cols:
            v = ne.copy(); v[:, wine_cols] = permute_within(ne[:, wine_cols], vintage, rng)
            variants["wine cols permuted within vintage"] = v
        if user_cols:
            v = ne.copy(); v[:, user_cols] = permute_within(ne[:, user_cols], reviewer, rng)
            variants["reviewer cols permuted within reviewer"] = v
        if kind == "hgb":
            model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                                  early_stopping=False, random_state=SEED).fit(nf, y_fit)
            scores = {v: r2(np.clip(model.predict(x), 1, 5)) for v, x in variants.items()}
        else:
            scaler = StandardScaler().fit(nf)
            xf = scaler.transform(nf)
            if text:
                xf = sparse.hstack([t_fit, sparse.csr_matrix(xf)], format="csr")
            model = regressor(choices["G"]["regression"]["alpha"] if text else 10.0).fit(xf, y_fit)
            def predict(x):
                x = scaler.transform(x)
                return model.predict(sparse.hstack([t_eval, sparse.csr_matrix(x)], format="csr") if text else x)
            scores = {v: r2(predict(x)) for v, x in variants.items()}
        for variant, score in scores.items():
            records.append({"model": name, "eval_features": variant, "validation_r2": score})
            print(f"{name:42s} {variant:42s} R2={score:.3f}", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out_dir / "leakage_permutation_check.csv", index=False)
    return frame


# ---------------------------------------------------------------- report

ABOUT = {**{k: v["about"] for k, v in EXPERIMENTS.items()},
         "G_hgb": "text + reviewer + wine; HistGradientBoosting on [out-of-fold text prediction, reviewer features, "
                  "vintage-constant wine features (displayed average, log count)]",
         "H": "step 4: Ridge on text predicts y - user_mean; user_mean added back (classes: prediction cut at 3 and 4)"}


def load_rows(out_dir, phase):
    rows = {}
    for stage in ("step3", "step4"):
        path = out_dir / "predictions" / f"{stage}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        for key in z.files:
            parts = key.split("__")
            if parts[0] != phase or len(parts) != 4:
                continue
            _, name, task, kind = parts
            rows.setdefault(name, {})[f"{task}_{kind}"] = z[key]
        eval_rows = z[f"{phase}__rows"]
    return rows, eval_rows


def score_all(data, out_dir, phase, draws_seed=SEED):
    rows, eval_rows = load_rows(out_dir, phase)
    truth, wines = data["ratings"][eval_rows], data["wines"][eval_rows]
    draws = bootstrap_draws(wines, BOOTSTRAP, seed=draws_seed)
    scored = {}
    for name in [*EXPERIMENTS, "G_hgb", "H"]:
        if name not in rows:
            continue
        r = rows[name]
        reg_pred = r["regression_pred"]
        if "classification_pred" in r:
            band_pred = r["classification_pred"].astype(int)
            low = r["classification_proba"][:, 0]
        else:  # H: classes from the predicted rating
            band_pred, low = to_bands(reg_pred), -reg_pred
        scored[name] = evaluate_row(truth, reg_pred, band_pred, low, draws)
    return scored, eval_rows, draws


def table(scored, choices, phase):
    records = []
    for name, s in scored.items():
        reg, clf, smp = s["regression"], s["classification"], s["samples"]
        rec = {"experiment": name, "phase": phase, "description": ABOUT[name],
               "chosen_regression": json.dumps(choices.get(name, {}).get("regression", {})),
               "chosen_classification": json.dumps(choices.get(name, {}).get("classification", {})),
               "mae": reg["mae"], "mae_ci_low": interval(smp["mae"])["low"], "mae_ci_high": interval(smp["mae"])["high"],
               "rmse": reg["rmse"], "r2": reg["r2"], "r2_ci_low": interval(smp["r2"])["low"],
               "r2_ci_high": interval(smp["r2"])["high"], "spearman": reg["spearman"]}
        for band in ("low", "medium", "high"):
            rec[f"mae_{band}"] = reg["mae_by_band"][band]["mae"]
            rec[f"n_{band}"] = reg["mae_by_band"][band]["support"]
        rec["regression_cut_macro_f1"] = reg["bands_at_3_and_4"]["macro_f1"]
        rec["classes_from"] = "regression cut at 3/4" if name == "H" else ("dummy" if name == "A" else "classifier")
        rec["accuracy"] = clf["accuracy"]
        rec["macro_f1"] = clf["macro_f1"]
        rec["macro_f1_ci_low"] = interval(smp["macro_f1"])["low"]
        rec["macro_f1_ci_high"] = interval(smp["macro_f1"])["high"]
        for band, pc in clf["per_class"].items():
            for metric in ("precision", "recall", "f1"):
                rec[f"{band}_{metric}"] = pc[metric]
        rec["confusion_matrix_rows_true_low_med_high"] = json.dumps(clf["confusion_matrix"])
        records.append(rec)
    return pd.DataFrame(records)


def paired(scored):
    records = []
    for a, b in PAIRS:
        if a not in scored or b not in scored:
            continue
        for metric in ("mae", "r2", "macro_f1"):
            pa = scored[a]["regression" if metric != "macro_f1" else "classification"][metric]
            pb = scored[b]["regression" if metric != "macro_f1" else "classification"][metric]
            diff = scored[b]["samples"][metric] - scored[a]["samples"][metric]
            ci = interval(diff)
            records.append({"comparison": f"{b} - {a}", "metric": metric, "difference": pb - pa,
                            "ci_low": ci["low"], "ci_high": ci["high"],
                            "excludes_zero": not (ci["low"] <= 0 <= ci["high"])})
    return pd.DataFrame(records)


def bucket_gain(data, eval_rows, scored_rows, k, draws):
    """R² gain of E over B inside each reviewer ratings_count bucket (bucket's own variance)."""
    count = data["ctx"]["user_ratings_count"].to_numpy()[eval_rows]
    truth = data["ratings"][eval_rows]
    pb, pe = scored_rows["B"]["regression_pred"], scored_rows["E"]["regression_pred"]
    result = []
    for low, high, name in BUCKETS:
        mask = (count >= low) & (count <= high)

        def gain(index):
            m = mask[index]
            t, b, e = truth[index][m], pb[index][m], pe[index][m]
            sst = ((t - t.mean()) ** 2).sum()
            return np.nan if sst == 0 else (((t - b) ** 2).sum() - ((t - e) ** 2).sum()) / sst
        point = gain(np.arange(len(truth)))
        boot = np.asarray([gain(d) for d in draws])
        ci = interval(boot)
        result.append({"bucket": name, "n": int(mask.sum()), "r2_gain": float(point), "ci_low": ci["low"], "ci_high": ci["high"]})
    return pd.DataFrame(result)


def plot(data, eval_rows, k, gains, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = data["ctx"].iloc[eval_rows]
    um = reviewer_features(rows["user_ratings_count"], rows["user_ratings_sum"], rows["rating"], data["mu"], k)["user_mean"]
    truth = data["ratings"][eval_rows]
    ink, muted, blue = "#191919", "#666666", "#257de0"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    hb = ax.hexbin(um, truth, gridsize=45, bins="log", cmap="Blues", mincnt=1, linewidths=0)
    bins = np.linspace(np.percentile(um, 0.5), np.percentile(um, 99.5), 16)
    centers, means = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (um >= lo) & (um < hi)
        if m.sum() >= 30:
            centers.append((lo + hi) / 2)
            means.append(truth[m].mean())
    ax.plot([1, 5], [1, 5], color=muted, lw=1, ls="--", label="y = x")
    ax.plot(centers, means, color=ink, lw=2, marker="o", ms=4, label="mean true rating per bin")
    ax.set(xlim=(2.4, 5), ylim=(0.9, 5.1), xlabel=f"reviewer user_mean (leave-one-out, k = {k})",
           ylabel="true review rating", title="Test reviews: reviewer's usual score vs. rating")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.colorbar(hb, ax=ax, label="reviews (log scale)")
    ax = axes[1]
    x = np.arange(len(gains))
    err = np.vstack([gains["r2_gain"] - gains["ci_low"], gains["ci_high"] - gains["r2_gain"]])
    ax.bar(x, gains["r2_gain"], color=blue, width=0.6)
    ax.errorbar(x, gains["r2_gain"], yerr=err, fmt="none", ecolor=ink, elinewidth=1, capsize=3)
    ax.axhline(0, color=muted, lw=1)
    ax.set_xticks(x, [f"{b}\n(n = {n:,})" for b, n in zip(gains["bucket"], gains["n"])])
    ax.set(xlabel="reviewer ratings_count on Vivino", ylabel="R² gain, E (text + reviewer) minus B (text)",
           title="R² gain by reviewer history (test, 95% CI)")
    for spine in ("top", "right"):
        for a in axes:
            a.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def band_counts(data):
    records = []
    for name in ("train", "validation", "test"):
        b = data["bands"][data["split"] == name]
        records.append({"split": name, "reviews": len(b), "low": int((b == 0).sum()),
                        "medium": int((b == 1).sum()), "high": int((b == 2).sum())})
    return pd.DataFrame(records)


def report(data, out_dir, results_dir):
    choices = json.loads((out_dir / "choices_step3.json").read_text())
    if (out_dir / "choices_step4.json").exists():
        choices.update(json.loads((out_dir / "choices_step4.json").read_text()))
    tables, differences = [], []
    for phase in ("validation", "test"):
        scored, eval_rows, draws = score_all(data, out_dir, phase)
        tables.append(table(scored, choices, phase))
        differences.append(paired(scored).assign(phase=phase))
        if phase == "test":
            test_scored, test_rows, test_draws = scored, eval_rows, draws
    full = pd.concat(tables)
    full[full.phase == "validation"].to_csv(out_dir / "context_features_validation.csv", index=False)
    test_table = full[full.phase == "test"]
    test_table.to_csv(results_dir / "context_features_results.csv", index=False)
    diffs = pd.concat(differences)
    diffs.to_csv(out_dir / "paired_differences.csv", index=False)
    band_counts(data).to_csv(out_dir / "band_counts.csv", index=False)

    # Leakage guard: anything above R² 0.7 is stopped until checked.
    suspicious = test_table[test_table.r2 > 0.7]
    if len(suspicious):
        raise RuntimeError(f"R² above 0.7 for {list(suspicious.experiment)}: check leakage before reporting")

    rows, _ = load_rows(out_dir, "test")
    k_e = choices["E"]["regression"]["k"]
    gains = bucket_gain(data, test_rows, rows, k_e, test_draws)
    gains.to_csv(out_dir / "r2_gain_by_reviewer_bucket.csv", index=False)
    plot(data, test_rows, k_e, gains, results_dir / "context_features_diagnostics.png")

    # Leakage sanity: what a NON-leave-one-out reviewer mean would score (reviewer features only, test).
    ctx = data["ctx"].iloc[test_rows]
    naive = np.where(ctx["user_ratings_count"] > 0, ctx["user_ratings_sum"] / ctx["user_ratings_count"].clip(lower=1), data["mu"])
    loo = reviewer_features(ctx["user_ratings_count"], ctx["user_ratings_sum"], ctx["rating"], data["mu"], k_e)["user_mean"]
    truth = data["ratings"][test_rows]
    small = ctx["user_ratings_count"].to_numpy() <= 4
    leak = {"corr_target_naive_mean_all": float(np.corrcoef(naive, truth)[0, 1]),
            "corr_target_loo_mean_all": float(np.corrcoef(loo, truth)[0, 1]),
            "corr_target_naive_mean_count_le4": float(np.corrcoef(naive[small], truth[small])[0, 1]),
            "corr_target_loo_mean_count_le4": float(np.corrcoef(loo[small], truth[small])[0, 1]),
            "n_count_le4": int(small.sum())}
    (out_dir / "leakage_check.json").write_text(json.dumps(leak, indent=2) + "\n")

    variance_markdown(test_table, diffs[diffs.phase == "test"], results_dir / "variance_decomposition.md")
    print(test_table[["experiment", "mae", "rmse", "r2", "spearman", "macro_f1", "accuracy", "regression_cut_macro_f1"]].round(4).to_string())
    print(diffs[diffs.phase == "test"].round(4).to_string())
    print(gains.round(4).to_string())
    print(json.dumps(leak, indent=2))


def variance_markdown(t, d, path):
    t = t.set_index("experiment")
    r2 = t["r2"]

    def diff(cmp, metric="r2"):
        row = d[(d.comparison == cmp) & (d.metric == metric)].iloc[0]
        return f"{row.difference:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}]"
    lines = [
        "# How much of a rating do the words, the person and the wine explain?", "",
        "Test split (14,505 reviews, 198 wines), Ridge regression, R² on the 1-5 rating. "
        "Gains are paired differences over text only with 95% CIs from 1,000 wine-bootstrap resamples.", "",
        "| Source | Model | R² | R² gained over text only [95% CI] |", "|---|---|---:|---:|",
        f"| words | B: text only | {r2['B']:.3f} | (reference) |",
        f"| person alone | C: reviewer features only | {r2['C']:.3f} | — |",
        f"| wine alone | D: wine features only | {r2['D']:.3f} | — |",
        f"| words + person | E: text + reviewer | {r2['E']:.3f} | {diff('E - B')} |",
        f"| words + wine | F: text + wine | {r2['F']:.3f} | {diff('F - B')} |",
        f"| words + person + wine | G: text + reviewer + wine | {r2['G']:.3f} | {diff('G - B')} |",
        f"| same, boosted stack | G_hgb | {r2['G_hgb']:.3f} | {diff('G_hgb - B')} |",
        "",
        "## In plain words", "",
        f"- **The words** of a review explain about {r2['B']:.0%} of the variation in star ratings.",
        f"- **The person** explains about {r2['C']:.0%} on their own, and adds about "
        f"{(r2['E'] - r2['B']) * 100:.0f} percentage points on top of the words: how a reviewer usually scores is the largest "
        "piece of information missing from the text.",
        f"- **The wine** explains about {r2['D']:.0%} on its own and adds about {(r2['F'] - r2['B']) * 100:.0f} percentage points on top of the words.",
        f"- **Words + person + wine** explain about {r2['G']:.0%} with a linear model ({r2['G_hgb']:.0%} with the boosted stack). "
        f"The two context gains overlap only slightly ({r2['E'] - r2['B']:+.3f} + {r2['F'] - r2['B']:+.3f} vs {r2['G'] - r2['B']:+.3f} together).",
        f"- About {1 - r2['G_hgb']:.0%} of the variation is explained by none of them "
        "(rating noise, 0.1-step rounding, mood, things the review does not say).",
        "",
        "This is an incremental decomposition, not an exact variance partition: each gain is measured on top of "
        "text only, with the same Ridge model and test split. The wine features are flagged as metadata: "
        "the vintage average is known at prediction time but includes other reviews of the same wine.",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("step3", "step4", "leakcheck", "report"))
    parser.add_argument("--flat", type=Path, default=Path("data/wine_reviews_flat.jsonl"))
    parser.add_argument("--context", type=Path, default=Path("data/context/review_context.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/context"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    np.random.seed(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load(args.flat, args.context)
    if args.smoke:  # pipeline check on a small subsample; never for results
        rng = np.random.default_rng(SEED)
        data["phases"] = {p: tuple(np.sort(rng.choice(r, min(len(r), n), replace=False)) for r, n in zip(rows, (4000, 1500)))
                          for p, rows in data["phases"].items()}
    print(f"mu (train mean) = {data['mu']:.4f}", flush=True)
    {"step3": step3, "step4": step4, "leakcheck": leakcheck}.get(args.step, lambda d, o: report(d, o, args.results_dir))(data, args.out_dir)
