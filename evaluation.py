"""Shared evaluation for every rating model: one set of metrics, wine-level bootstrap CIs.

Bands are fixed: low < 3, medium 3 to < 4, high >= 4 (labels 0, 1, 2).
Accuracy is deliberately not reported: always predicting "high" already scores 0.825.
"""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

CLASS_NAMES = ("low", "medium", "high")


def to_bands(ratings) -> np.ndarray:
    ratings = np.asarray(ratings, dtype=float)
    return np.where(ratings < 3, 0, np.where(ratings < 4, 1, 2))


def _confusion(truth, predicted) -> np.ndarray:
    return np.bincount(truth * 3 + predicted, minlength=9).reshape(3, 3)


def _per_class(matrix: np.ndarray) -> dict:
    """Precision, recall and F1 per band from a 3x3 confusion matrix (rows = truth)."""
    true_positive = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0).astype(float)
    actual = matrix.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, true_positive / predicted, 0.0)
        recall = np.where(actual > 0, true_positive / actual, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": actual}


def _quadratic_kappa(matrix: np.ndarray) -> float:
    weights = np.subtract.outer(np.arange(3), np.arange(3)) ** 2
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / max(matrix.sum(), 1)
    denominator = (weights * expected).sum()
    return float(1 - (weights * matrix).sum() / denominator) if denominator else 0.0


def low_pr_auc(true_bands, low_score) -> float:
    """Average precision for detecting low reviews; higher score = more likely low."""
    is_low = np.asarray(true_bands) == 0
    if not is_low.any():
        return float("nan")
    return float(average_precision_score(is_low, low_score))


def band_metrics(true_bands, predicted_bands, low_score=None) -> dict:
    truth = np.asarray(true_bands, dtype=int)
    predicted = np.asarray(predicted_bands, dtype=int)
    matrix = _confusion(truth, predicted)
    per_class = _per_class(matrix)
    result = {
        "macro_f1": float(per_class["f1"].mean()),
        "balanced_accuracy": float(per_class["recall"].mean()),
        "quadratic_kappa": _quadratic_kappa(matrix),
        "per_class": {
            name: {key: float(per_class[key][k]) for key in ("precision", "recall", "f1", "support")}
            for k, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": "rows = true band, columns = predicted band, order low/medium/high",
    }
    if low_score is not None:
        result["low_pr_auc"] = low_pr_auc(truth, low_score)
        result["low_base_rate"] = float((truth == 0).mean())
    return result


def rating_metrics(true_ratings, predicted_ratings) -> dict:
    """Numeric metrics plus the band metrics obtained by cutting predictions at 3 and 4."""
    truth = np.asarray(true_ratings, dtype=float)
    predicted = np.asarray(predicted_ratings, dtype=float)
    if truth.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Predictions must be finite and match the target shape")
    bands = to_bands(truth)
    errors = np.abs(truth - predicted)
    by_band = {
        name: {"support": int((bands == k).sum()),
               "mae": float(errors[bands == k].mean()),
               "bias": float((predicted - truth)[bands == k].mean())}
        for k, name in enumerate(CLASS_NAMES) if (bands == k).any()
    }
    residual = ((truth - predicted) ** 2).sum()
    total = ((truth - truth.mean()) ** 2).sum()
    return {
        "mae": float(errors.mean()),
        "rmse": float(np.sqrt(((truth - predicted) ** 2).mean())),
        "r2": float(1 - residual / total) if total else float("nan"),
        "spearman": _spearman(truth, predicted),
        "mae_by_band": by_band,
        "macro_band_mae": float(np.mean([v["mae"] for v in by_band.values()])),
        "bands_at_3_and_4": band_metrics(bands, to_bands(predicted), low_score=-predicted),
    }


def _spearman(truth, predicted) -> float:
    if np.ptp(predicted) == 0:
        return 0.0
    return float(spearmanr(truth, predicted).statistic)


# Headline numbers that get bootstrap confidence intervals.
CLASSIFICATION_HEADLINE = {
    "macro_f1": lambda m: m["macro_f1"],
    "low_f1": lambda m: m["per_class"]["low"]["f1"],
    "low_recall": lambda m: m["per_class"]["low"]["recall"],
    "low_precision": lambda m: m["per_class"]["low"]["precision"],
    "medium_f1": lambda m: m["per_class"]["medium"]["f1"],
    "quadratic_kappa": lambda m: m["quadratic_kappa"],
    "low_pr_auc": lambda m: m["low_pr_auc"],
}
REGRESSION_HEADLINE = {
    "mae": lambda m: m["mae"],
    "low_mae": lambda m: m["mae_by_band"]["low"]["mae"],
    "medium_mae": lambda m: m["mae_by_band"]["medium"]["mae"],
    "high_mae": lambda m: m["mae_by_band"]["high"]["mae"],
    "macro_band_mae": lambda m: m["macro_band_mae"],
    "r2": lambda m: m["r2"],
    "spearman": lambda m: m["spearman"],
    "band_macro_f1": lambda m: m["bands_at_3_and_4"]["macro_f1"],
    "low_pr_auc": lambda m: m["bands_at_3_and_4"]["low_pr_auc"],
}
LOWER_IS_BETTER = {"mae", "low_mae", "medium_mae", "high_mae", "macro_band_mae"}


def evaluate_prediction(task, true_ratings, prediction, low_score=None) -> dict:
    """task 'classification': prediction = bands; task 'regression': prediction = ratings."""
    if task == "classification":
        return band_metrics(to_bands(true_ratings), prediction, low_score)
    return rating_metrics(true_ratings, prediction)


def headline(task, metrics) -> dict:
    table = CLASSIFICATION_HEADLINE if task == "classification" else REGRESSION_HEADLINE
    return {name: float(get(metrics)) for name, get in table.items()}


def bootstrap_draws(groups, repetitions=2000, seed=42) -> list[np.ndarray]:
    """Row indices for each bootstrap sample, resampling whole groups (wines) with replacement.

    Reviews of one wine are correlated, so resampling single reviews would make
    the intervals too narrow. The same draws are reused for every model (paired).
    """
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        chosen = rng.integers(0, len(unique), len(unique))
        draws.append(np.concatenate([members[g] for g in chosen]))
    return draws


def bootstrap_headline(task, true_ratings, prediction, low_score, draws) -> dict[str, np.ndarray]:
    """Headline metrics for every bootstrap sample: {metric: array(repetitions)}."""
    true_ratings = np.asarray(true_ratings)
    prediction = np.asarray(prediction)
    low_score = None if low_score is None else np.asarray(low_score)
    samples = {}
    for index in draws:
        score = None if low_score is None else low_score[index]
        values = headline(task, evaluate_prediction(task, true_ratings[index], prediction[index], score))
        for name, value in values.items():
            samples.setdefault(name, []).append(value)
    return {name: np.asarray(values) for name, values in samples.items()}


def interval(values, level=0.95) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    tail = (1 - level) / 2 * 100
    return {"low": float(np.percentile(values, tail)), "high": float(np.percentile(values, 100 - tail))}


def paired_difference(samples, baseline_samples, point, baseline_point) -> dict:
    """Model minus baseline, with a percentile CI from the shared bootstrap draws."""
    result = {}
    for name in samples:
        difference = samples[name] - baseline_samples[name]
        ci = interval(difference)
        better = (point[name] < baseline_point[name]) if name in LOWER_IS_BETTER else (point[name] > baseline_point[name])
        result[name] = {
            "difference": float(point[name] - baseline_point[name]),
            "ci95": ci,
            "verdict": "within noise" if ci["low"] <= 0 <= ci["high"] else ("better" if better else "worse"),
        }
    return result
