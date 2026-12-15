"""Rerun every model on one dataset and one wine-level split, with shared metrics.

Protocol, for each split seed:
  1. fit on train, score validation (the only place choices may be made);
  2. refit on train + validation, score test once.
Hyperparameters are the ones the earlier grouped-CV study chose on train + validation
(results/experiments, results/semantic, results/robust); nothing here is tuned on test.
Seed 42 is the primary split and gets wine-level bootstrap CIs; other seeds show
how much the numbers move when the wines are split differently.

  python run_evaluation.py fit --seeds 42 7 123 2024 9001
  python run_evaluation.py report
"""

import argparse
import json
import platform
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from evaluation import (
    bootstrap_draws, bootstrap_headline, evaluate_prediction, headline, interval, paired_difference,
)
from wine_experiments import StudyConfig, make_study_estimator, make_study_features
from wine_training import load_reviews, rating_band, split_reviews

# name, task, feature preset, estimator kind and its CV-chosen parameters, and what the row tests.
MODELS = [
    dict(name="majority", task="classification", features="word", kind="dummy",
         about="always predicts high"),
    dict(name="logreg_tfidf_stats", task="classification", features="word_stats", kind="logreg", C=1.0, power=1.0,
         about="baseline: LogReg, word TF-IDF + text statistics, balanced weights"),
    dict(name="logreg_word_char_soft", task="classification", features="word_char", kind="logreg", C=1.0, power=0.5,
         about="LogReg, word+char TF-IDF, softer class weights (earlier best)"),
    dict(name="linear_svc_word_char", task="classification", features="word_char", kind="svc", C=1.0, power=1.0,
         about="linear SVM, word+char TF-IDF, balanced weights"),
    dict(name="complement_nb", task="classification", features="word", kind="complement_nb", alpha=0.1,
         about="Complement Naive Bayes, word TF-IDF"),
    dict(name="nb_svm", task="classification", features="word", kind="nb_svm", C=1.0, balanced=True,
         about="NB-SVM (Wang & Manning), one-vs-rest"),
    dict(name="logreg_minilm", task="classification", features="embeddings", kind="logreg", C=3.0, power=0.5,
         about="LogReg on frozen MiniLM embeddings, softer class weights"),
    dict(name="median", task="regression", features="word", kind="dummy",
         about="always predicts the training median"),
    dict(name="ridge_tfidf", task="regression", features="word", kind="ridge", alpha=10.0, power=0.0,
         about="baseline: Ridge, word TF-IDF"),
    dict(name="ridge_word_char", task="regression", features="word_char", kind="ridge", alpha=10.0, power=0.0,
         about="Ridge, word+char TF-IDF, no weighting"),
    dict(name="ridge_word_char_weighted", task="regression", features="word_char", kind="ridge", alpha=10.0, power=1.0,
         about="Ridge, word+char TF-IDF, band-balanced weights (weighting only)"),
    dict(name="ridge_minilm", task="regression", features="embeddings", kind="ridge", alpha=10.0, power=0.0,
         about="Ridge, MiniLM embeddings, no weighting (embeddings only)"),
    dict(name="ridge_minilm_weighted", task="regression", features="embeddings", kind="ridge", alpha=10.0, power=1.0,
         about="Ridge, MiniLM embeddings, band-balanced weights (both; the earlier MiniLM row)"),
    dict(name="svr_word_char", task="regression", features="word_char", kind="svr", C=0.1, epsilon=0.0,
         about="linear SVR, word+char TF-IDF (earlier best MAE)"),
]
BASELINES = {"classification": "logreg_tfidf_stats", "regression": "ridge_tfidf"}
PRIMARY_SEED = 42


def low_score(estimator, features, task, prediction):
    """Higher = more likely a low review. Regression: the negated predicted rating."""
    if task == "regression":
        return -prediction
    classes = list(estimator.classes_)
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(features)[:, classes.index(0)]
    return estimator.decision_function(features)[:, classes.index(0)]


def fit_seed(reviews, seed, config, output_dir):
    splits, groups = split_reviews(reviews, seed)
    texts = np.asarray([r.text for r in reviews], dtype=object)
    ratings = np.asarray([r.rating for r in reviews])
    bands = np.asarray([rating_band(r) for r in ratings])
    phases = {
        "validation": (splits["train"], splits["validation"]),
        "test": (np.sort(np.concatenate([splits["train"], splits["validation"]])), splits["test"]),
    }
    saved, log = {}, {"seed": seed, "phases": {}}
    for phase, (fit_rows, eval_rows) in phases.items():
        saved[f"{phase}_rows"] = eval_rows
        saved[f"{phase}_ratings"] = ratings[eval_rows]
        saved[f"{phase}_groups"] = groups[eval_rows]
        log["phases"][phase] = {"fit_rows": len(fit_rows), "eval_rows": len(eval_rows), "models": {}}
        for preset in dict.fromkeys(m["features"] for m in MODELS):
            start = time.perf_counter()
            features = make_study_features(preset, config)
            x_fit = features.fit_transform(texts[fit_rows])
            x_eval = features.transform(texts[eval_rows])
            print(f"seed {seed} {phase}: {preset} features {x_fit.shape[1]:,} in {time.perf_counter() - start:.0f}s", flush=True)
            for spec in (m for m in MODELS if m["features"] == preset):
                estimator = make_study_estimator(spec, seed)
                target = bands if spec["task"] == "classification" else ratings
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    estimator.fit(x_fit, target[fit_rows])
                prediction = estimator.predict(x_eval)
                saved[f"{phase}__{spec['name']}__prediction"] = prediction.astype(np.float32)
                saved[f"{phase}__{spec['name']}__low_score"] = np.asarray(
                    low_score(estimator, x_eval, spec["task"], prediction), dtype=np.float32)
                log["phases"][phase]["models"][spec["name"]] = {
                    "fit_seconds": time.perf_counter() - start, "warnings": sorted({str(w.message)[:200] for w in caught})}
                print(f"  {spec['name']}: {time.perf_counter() - start:.0f}s", flush=True)
            del features, x_fit, x_eval
    np.savez_compressed(output_dir / "predictions" / f"seed{seed}.npz", **saved)
    (output_dir / "predictions" / f"seed{seed}_log.json").write_text(json.dumps(log, indent=2) + "\n")


def load_phase(path, phase):
    data = np.load(path)
    truth, groups = data[f"{phase}_ratings"], data[f"{phase}_groups"]
    models = {}
    for spec in MODELS:
        prediction = data[f"{phase}__{spec['name']}__prediction"].astype(float)
        if spec["task"] == "classification":
            prediction = prediction.astype(int)
        models[spec["name"]] = (prediction, data[f"{phase}__{spec['name']}__low_score"].astype(float))
    return truth, groups, models


def report(output_dir, repetitions):
    files = sorted((output_dir / "predictions").glob("seed*.npz"), key=lambda p: int(p.stem[4:]))
    seeds = [int(p.stem[4:]) for p in files]
    if PRIMARY_SEED not in seeds:
        raise ValueError("Run the primary seed 42 first")
    result = {"protocol": __doc__.strip(), "seeds": seeds, "bootstrap_repetitions": repetitions,
              "bootstrap_unit": "wine groups (wines joined by identical review text), resampled with replacement",
              "baselines": BASELINES, "models": {m["name"]: {k: v for k, v in m.items() if k != "name"} for m in MODELS},
              "python": platform.python_version(),
              "versions": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "onnxruntime")}}

    per_seed = {}
    for path, seed in zip(files, seeds):
        per_seed[seed] = {}
        for phase in ("validation", "test"):
            truth, _, models = load_phase(path, phase)
            per_seed[seed][phase] = {
                name: evaluate_prediction(spec["task"], truth, *models[name])
                for name, spec in ((m["name"], m) for m in MODELS)}

    primary = per_seed[PRIMARY_SEED]
    result["primary_validation"] = primary["validation"]
    result["primary_test"] = primary["test"]

    truth, groups, models = load_phase(files[seeds.index(PRIMARY_SEED)], "test")
    draws = bootstrap_draws(groups, repetitions, seed=PRIMARY_SEED)
    samples, points, intervals = {}, {}, {}
    for spec in MODELS:
        name = spec["name"]
        print(f"bootstrap {name}", flush=True)
        samples[name] = bootstrap_headline(spec["task"], truth, *models[name], draws)
        points[name] = headline(spec["task"], primary["test"][name])
        intervals[name] = {metric: {"point": points[name][metric], "ci95": interval(values)}
                           for metric, values in samples[name].items()}
    result["primary_test_ci"] = intervals
    result["primary_test_vs_baseline"] = {
        spec["name"]: paired_difference(samples[spec["name"]], samples[BASELINES[spec["task"]]],
                                        points[spec["name"]], points[BASELINES[spec["task"]]])
        for spec in MODELS if spec["name"] != BASELINES[spec["task"]]}

    across = {}
    for spec in MODELS:
        values = {}
        for seed in seeds:
            for metric, value in headline(spec["task"], per_seed[seed]["test"][spec["name"]]).items():
                values.setdefault(metric, []).append(value)
        across[spec["name"]] = {m: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                    "min": float(np.min(v)), "max": float(np.max(v)), "values": v}
                                for m, v in values.items()}
    result["test_across_seeds"] = across
    (output_dir / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output_dir / "summary.md").write_text(markdown(result))
    print((output_dir / "summary.md").read_text())


def _ci(cell, digits=3):
    return f"{cell['point']:.{digits}f} [{cell['ci95']['low']:.{digits}f}, {cell['ci95']['high']:.{digits}f}]"


def _verdict(result, name, metric):
    if name not in result["primary_test_vs_baseline"]:
        return "baseline"
    v = result["primary_test_vs_baseline"][name][metric]
    return f"{v['difference']:+.3f} [{v['ci95']['low']:+.3f}, {v['ci95']['high']:+.3f}] {v['verdict']}"


def markdown(result):
    ci, test, across = result["primary_test_ci"], result["primary_test"], result["test_across_seeds"]
    names = lambda task: [m["name"] for m in MODELS if m["task"] == task]
    lines = [
        "# Evaluation summary", "",
        f"Test split of seed {PRIMARY_SEED}; 95% CIs from {result['bootstrap_repetitions']} wine-level bootstrap samples. "
        f"'vs baseline' is the paired difference with its CI; 'within noise' means the CI contains 0. "
        f"Across-seed columns: mean ± SD of the test value over split seeds {result['seeds']}.", "",
        "## Band classification (low < 3, medium 3 to < 4, high >= 4)", "",
        "| Model | Macro F1 [95% CI] | Low P / R / F1 | Medium F1 | High F1 | QWK | Low PR-AUC [95% CI] | Macro F1 vs baseline | Macro F1 across seeds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names("classification"):
        pc = test[name]["per_class"]
        lines.append(
            f"| {name} | {_ci(ci[name]['macro_f1'])} | {pc['low']['precision']:.2f} / {pc['low']['recall']:.2f} / {pc['low']['f1']:.2f} "
            f"| {pc['medium']['f1']:.3f} | {pc['high']['f1']:.3f} | {test[name]['quadratic_kappa']:.3f} "
            f"| {_ci(ci[name]['low_pr_auc'])} | {_verdict(result, name, 'macro_f1')} "
            f"| {across[name]['macro_f1']['mean']:.3f} ± {across[name]['macro_f1']['sd']:.3f} |")
    lines += [
        "", "## Rating regression (1-5)", "",
        "| Model | MAE [95% CI] | Low MAE [95% CI] | Medium MAE | High MAE | R² | Spearman | Band macro F1 (cut at 3, 4) | Low PR-AUC | MAE vs baseline | Low MAE vs baseline | MAE across seeds |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in names("regression"):
        b = test[name]["mae_by_band"]
        lines.append(
            f"| {name} | {_ci(ci[name]['mae'])} | {_ci(ci[name]['low_mae'])} | {b['medium']['mae']:.3f} | {b['high']['mae']:.3f} "
            f"| {test[name]['r2']:.3f} | {test[name]['spearman']:.3f} | {test[name]['bands_at_3_and_4']['macro_f1']:.3f} "
            f"| {test[name]['bands_at_3_and_4']['low_pr_auc']:.3f} | {_verdict(result, name, 'mae')} "
            f"| {_verdict(result, name, 'low_mae')} | {across[name]['mae']['mean']:.3f} ± {across[name]['mae']['sd']:.3f} |")
    lines += ["", "## Confusion matrices (test, seed 42; rows = true low/medium/high, columns = predicted)", ""]
    for name in names("classification"):
        lines.append(f"- {name}: {test[name]['confusion_matrix']}")
    lines += ["", "## Models", ""] + [f"- **{m['name']}**: {m['about']}" for m in MODELS]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("fit", "report"))
    parser.add_argument("--input", type=Path, default=Path("data/wine_reviews_flat.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[PRIMARY_SEED])
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--embedding-model-dir", default="artifacts/minilm")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.step == "report":
        report(args.output_dir, args.bootstrap)
    else:
        (args.output_dir / "predictions").mkdir(exist_ok=True)
        reviews = load_reviews(args.input)
        cache = (args.output_dir / "embedding_cache").resolve()
        config = StudyConfig(jobs=args.jobs, embedding_model_dir=str(Path(args.embedding_model_dir).resolve()),
                             embedding_cache_dir=str(cache))
        from semantic_features import prepare_embedding_cache
        # Frozen encoder: no fitting, no labels; cached once for all rows.
        prepare_embedding_cache([r.text for r in reviews], config.embedding_model_dir, str(cache), args.jobs)
        with threadpool_limits(limits=args.jobs):
            for seed in args.seeds:
                fit_seed(reviews, seed, config, args.output_dir)
