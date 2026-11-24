"""Predict numeric review ratings using the classification benchmark's grouped splits."""

import csv
import hashlib
import json
import math
import platform
import time
import warnings
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from wine_training import (
    CLASS_NAMES, LABELS, STATISTIC_NAMES, canonical_text, load_reviews,
    make_statistics_features, make_text_features, rating_band, split_reviews, write_json,
)


REGRESSION_MODELS = ("dummy_mean", "dummy_median", "ridge_tfidf", "ridge_tfidf_stats")


@dataclass(frozen=True)
class RegressionConfig:
    seed: int = 42
    max_features: int = 40000
    jobs: int = 4
    alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
    models: tuple[str, ...] = REGRESSION_MODELS


class BoundedRegressor(RegressorMixin, BaseEstimator):
    """Enforce the known 1–5 label bounds at training evaluation and inference."""

    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, features, target):
        self.regressor_ = clone(self.regressor).fit(features, target)
        return self

    def predict(self, features):
        check_is_fitted(self, "regressor_")
        return np.clip(self.regressor_.predict(features), 1.0, 5.0)


def regression_metrics(truth, predictions) -> dict:
    truth = np.asarray(truth, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if truth.shape != predictions.shape or not np.isfinite(predictions).all():
        raise ValueError("Predictions must be finite and match the target shape")
    bands = np.asarray([rating_band(float(value)) for value in truth])
    predicted_bands = np.asarray([rating_band(float(value)) for value in predictions])
    errors = np.abs(truth - predictions)
    by_band = {}
    for label, name in enumerate(CLASS_NAMES):
        mask = bands == label
        if mask.any():
            by_band[name] = {
                "support": int(mask.sum()),
                "mae": float(mean_absolute_error(truth[mask], predictions[mask])),
                "rmse": float(root_mean_squared_error(truth[mask], predictions[mask])),
                "bias": float(np.mean(predictions[mask] - truth[mask])),
            }
    return {
        "mae": float(mean_absolute_error(truth, predictions)),
        "rmse": float(root_mean_squared_error(truth, predictions)),
        "median_absolute_error": float(median_absolute_error(truth, predictions)),
        "r2": float(r2_score(truth, predictions)),
        "within_0_5": float(np.mean(errors <= 0.5)),
        "within_1_0": float(np.mean(errors <= 1.0)),
        "macro_band_mae": float(np.mean([v["mae"] for v in by_band.values()])),
        "by_rating_band": by_band,
        "band_accuracy": float(accuracy_score(bands, predicted_bands)),
        "band_macro_f1": float(f1_score(bands, predicted_bands, labels=LABELS, average="macro", zero_division=0)),
        "band_confusion_matrix": confusion_matrix(bands, predicted_bands, labels=LABELS).tolist(),
    }


def run_regression_benchmark(input_path: Path, output_dir: Path, config: RegressionConfig) -> dict:
    if not config.models or len(set(config.models)) != len(config.models) or set(config.models) - set(REGRESSION_MODELS):
        raise ValueError("Select unique regression model names")
    if min(config.max_features, config.jobs) < 1:
        raise ValueError("max_features and jobs must be positive")
    if not config.alphas or any(not math.isfinite(a) or a <= 0 for a in config.alphas):
        raise ValueError("Ridge alphas must be finite positive numbers")
    if output_dir.resolve() == input_path.resolve() or output_dir.resolve() in input_path.resolve().parents:
        raise ValueError("The output directory must be separate from the dataset")
    if (output_dir / "report.json").exists():
        previous = json.loads((output_dir / "report.json").read_text())
        if previous.get("task") != "regression":
            raise ValueError("This output directory contains a different task; choose a separate regression directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    reviews = load_reviews(input_path)
    splits, groups = split_reviews(reviews, config.seed)
    texts = np.asarray([r.text for r in reviews], dtype=object)
    target = np.asarray([r.rating for r in reviews], dtype=float)
    bands = np.asarray([rating_band(r.rating) for r in reviews])
    summary = {
        name: {
            "rows": len(indices), "wines": len({reviews[i].wine_id for i in indices}),
            "groups": len(set(groups[indices])),
            "class_counts": {CLASS_NAMES[k]: int(sum(bands[indices] == k)) for k in LABELS},
            "mean_rating": float(target[indices].mean()), "median_rating": float(np.median(target[indices])),
        }
        for name, indices in splits.items()
    }
    row_splits = {int(i): name for name, indices in splits.items() for i in indices}
    with (output_dir / "split_assignments.jsonl").open("w", encoding="utf-8") as output:
        for i, review in enumerate(reviews):
            output.write(json.dumps({
                "source_line": review.source_line, "wine_id": review.wine_id,
                "review_index": review.review_index, "group": int(groups[i]),
                "text_sha256": hashlib.sha256(canonical_text(review.text).encode()).hexdigest(),
                "split": row_splits[i],
            }) + "\n")
    metadata = {
        "task": "regression", "target": "review_rating", "rating_bounds": [1, 5],
        "prediction_policy": "Clip predictions to the known 1–5 range before evaluation and inference; retain decimal scores.",
        "input_file": str(input_path), "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "config": asdict(config), "python_version": platform.python_version(),
        "dependencies": {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")},
        "predictors": ["review_text"],
        "excluded_columns": ["wine_id", "wine_name", "rating", "review_index", "review_rating"],
        "split_policy": "Same split_reviews function and seed as classification; 60/20/20 stratified wine/text groups.",
        "splits": summary, "selection_metric": "validation MAE (lower is better)",
        "feature_fit_policy": "Fit TF-IDF and scaling on training only; refit final selected pipeline on train + validation.",
        "band_metrics_policy": "Secondary diagnostics: threshold continuous predictions at 3 and 4; selection uses continuous-rating MAE.",
        "text_statistics": STATISTIC_NAMES,
    }
    print(f"Regression: {len(reviews):,} reviews; split sizes: { {k:v['rows'] for k,v in summary.items()} }", flush=True)
    results, pipelines = [], {}
    with threadpool_limits(limits=config.jobs):
        feature_start = time.perf_counter()
        tfidf, statistics = make_text_features(config.max_features), make_statistics_features()
        text_train = tfidf.fit_transform(texts[splits["train"]])
        text_validation = tfidf.transform(texts[splits["validation"]])
        stats_train = statistics.fit_transform(texts[splits["train"]])
        stats_validation = statistics.transform(texts[splits["validation"]])
        representations = {
            "dummy_mean": (statistics, stats_train, stats_validation, "constant training mean"),
            "dummy_median": (statistics, stats_train, stats_validation, "constant training median"),
            "ridge_tfidf": (tfidf, text_train, text_validation, "TF-IDF"),
            "ridge_tfidf_stats": (
                FeatureUnion([("text", tfidf), ("statistics", statistics)]),
                sparse.hstack([text_train, stats_train], format="csr"),
                sparse.hstack([text_validation, stats_validation], format="csr"),
                "TF-IDF + standardized text statistics",
            ),
        }
        metadata["tfidf_vocabulary_size"] = text_train.shape[1]
        metadata["shared_feature_fit_seconds"] = time.perf_counter() - feature_start
        for name in config.models:
            features, train_matrix, validation_matrix, description = representations[name]
            trials, candidates = [], []
            alphas = config.alphas if name.startswith("ridge_") else (None,)
            for alpha in alphas:
                base = Ridge(alpha=alpha, solver="lsqr", tol=1e-4, max_iter=5000) if alpha is not None else DummyRegressor(strategy=name.removeprefix("dummy_"))
                estimator = BoundedRegressor(base)
                fit_start = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    estimator.fit(train_matrix, target[splits["train"]])
                fit_seconds = time.perf_counter() - fit_start
                scores = regression_metrics(target[splits["validation"]], estimator.predict(validation_matrix))
                trials.append({"alpha": alpha, "fit_seconds": fit_seconds, "fit_warnings": [str(w.message) for w in caught], "validation": scores})
                candidates.append(estimator)
            best = min(range(len(trials)), key=lambda i: trials[i]["validation"]["mae"])
            selected = trials[best]
            pipelines[name] = Pipeline([("features", features), ("regressor", candidates[best])])
            results.append({"model": name, "features": description, "selected_alpha": selected["alpha"],
                            "fit_seconds": selected["fit_seconds"], "validation": selected["validation"], "trials": trials})
            print(f"{name}: validation MAE={selected['validation']['mae']:.4f}, alpha={selected['alpha']}", flush=True)

        # Both the alpha and winning model are fixed before computing test scores.
        winner = min(results, key=lambda r: r["validation"]["mae"])["model"]
        metadata["selected_model"] = winner
        text_test, stats_test = tfidf.transform(texts[splits["test"]]), statistics.transform(texts[splits["test"]])
        test_matrices = {
            "dummy_mean": stats_test, "dummy_median": stats_test, "ridge_tfidf": text_test,
            "ridge_tfidf_stats": sparse.hstack([text_test, stats_test], format="csr"),
        }
        predictions = {}
        for result in results:
            name = result["model"]
            predictions[name] = pipelines[name].named_steps["regressor"].predict(test_matrices[name])
            result["test"] = regression_metrics(target[splits["test"]], predictions[name])
            joblib.dump({"pipeline": pipelines[name], "metadata": {**metadata, "model": name, "trained_on": ["train"]}}, model_dir / f"{name}.joblib", compress=3)
        final_pipeline = clone(pipelines[winner])
        final_train = np.sort(np.concatenate([splits["train"], splits["validation"]]))
        final_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            final_pipeline.fit(texts[final_train], target[final_train])
        fit_seconds = time.perf_counter() - final_start
        predictions["final_model"] = final_pipeline.predict(texts[splits["test"]])
        metadata["final_model"] = {
            "model": winner, "trained_on": ["train", "validation"], "training_rows": len(final_train),
            "fit_seconds": fit_seconds, "fit_warnings": [str(w.message) for w in caught],
            "test": regression_metrics(target[splits["test"]], predictions["final_model"]),
            "artifact": str(model_dir / "best.joblib"),
        }
        joblib.dump({"pipeline": final_pipeline, "metadata": metadata}, model_dir / "best.joblib", compress=3)

    with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as output:
        for offset, idx in enumerate(splits["test"]):
            output.write(json.dumps({"source_line": reviews[idx].source_line, "wine_id": reviews[idx].wine_id,
                                     "review_rating": reviews[idx].rating,
                                     "predictions": {name: float(values[offset]) for name, values in predictions.items()}}) + "\n")
    metrics = ("mae", "rmse", "r2", "macro_band_mae", "within_0_5", "band_macro_f1")
    fields = ["model", "features", "selected_alpha"] + [f"{s}_{m}" for s in ("validation", "test") for m in metrics]
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for result in sorted(results, key=lambda r: r["validation"]["mae"]):
            writer.writerow({**{k: result[k] for k in ("model", "features", "selected_alpha")},
                             **{f"{s}_{m}": result[s][m] for s in ("validation", "test") for m in metrics}})
    metadata["total_seconds"] = time.perf_counter() - started
    report = {**metadata, "models": results}
    write_json(output_dir / "report.json", report)
    print(f"Selected {winner}; final test MAE={metadata['final_model']['test']['mae']:.4f}. Output: {output_dir}", flush=True)
    return report
