"""Train and evaluate wine-review rating classifiers without sharing wines across splits."""

import csv
import hashlib
import json
import math
import platform
import re
import time
import unicodedata
import warnings
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from clean_reviews import count_words, normalize_review_text


CLASS_NAMES = ("low", "medium", "high")
LABELS = (0, 1, 2)
MODEL_NAMES = (
    "dummy", "logreg_l2", "linear_svc", "multinomial_nb",
    "hist_gradient_boosting", "random_forest",
)
TARGET = {"low": "1 <= review_rating < 3", "medium": "3 <= review_rating < 4", "high": "4 <= review_rating <= 5"}
STATISTIC_NAMES = (
    "log_char_count", "log_word_count", "mean_word_length", "unique_word_ratio",
    "uppercase_letter_ratio", "digit_ratio", "punctuation_ratio",
    "log_exclamation_count", "log_question_count", "log_sentence_count",
    "mean_sentence_word_count",
)


@dataclass(frozen=True)
class Review:
    source_line: int
    wine_id: int
    review_index: int
    text: str
    rating: float


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    max_features: int = 40000
    svd_components: int = 128
    trees: int = 200
    boosting_iterations: int = 150
    jobs: int = 4
    models: tuple[str, ...] = MODEL_NAMES


def rating_band(rating: float) -> int:
    if isinstance(rating, bool) or not isinstance(rating, (int, float)):
        raise ValueError("review_rating must be a finite number between 1 and 5")
    if not math.isfinite(rating) or not 1 <= rating <= 5:
        raise ValueError("review_rating must be a finite number between 1 and 5")
    return 0 if rating < 3 else 1 if rating < 4 else 2


def canonical_text(text: str) -> str:
    return normalize_review_text(text)[0].casefold()


def load_reviews(path: Path) -> list[Review]:
    reviews = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                text = row["review_text"]
                if not isinstance(text, str) or count_words(normalize_review_text(text)[0]) < 5:
                    raise ValueError("review_text must contain at least five words")
                rating_band(row["review_rating"])
                wine_id = row["wine_id"]
                if isinstance(wine_id, bool) or not isinstance(wine_id, int) or wine_id <= 0:
                    raise ValueError("wine_id must be a positive integer")
                reviews.append(Review(line_number, wine_id, row.get("review_index", line_number), text, float(row["review_rating"])))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}, line {line_number}: {error}") from error
    if not reviews:
        raise ValueError("The input contains no reviews")
    if set(rating_band(r.rating) for r in reviews) != set(LABELS):
        raise ValueError("The dataset must contain all three rating bands")
    return reviews


def leakage_groups(reviews: list[Review]) -> np.ndarray:
    """Join wines transitively when they share the same normalized review text."""
    parents = {r.wine_id: r.wine_id for r in reviews}

    def root(wine_id):
        while parents[wine_id] != wine_id:
            parents[wine_id] = parents[parents[wine_id]]
            wine_id = parents[wine_id]
        return wine_id

    owners = {}
    for review in reviews:
        key = canonical_text(review.text)
        if key in owners:
            first, second = root(review.wine_id), root(owners[key])
            parents[max(first, second)] = min(first, second)
        else:
            owners[key] = review.wine_id
    return np.asarray([root(r.wine_id) for r in reviews])


def split_reviews(reviews: list[Review], seed: int) -> tuple[dict, np.ndarray]:
    groups = leakage_groups(reviews)
    labels = np.asarray([rating_band(r.rating) for r in reviews])
    if len(set(groups)) < 5:
        raise ValueError("At least five independent wine/text groups are required")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [test for _, test in splitter.split(np.zeros(len(reviews)), labels, groups)]
    splits = {
        "train": np.sort(np.concatenate(folds[2:])),
        "validation": np.sort(folds[1]),
        "test": np.sort(folds[0]),
    }
    group_sets = [set(groups[indices]) for indices in splits.values()]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i)):
        raise RuntimeError("Wine/text groups overlap across splits")
    for name, indices in splits.items():
        if set(labels[indices]) != set(LABELS):
            raise ValueError(f"The {name} split lacks a rating band; use more independent groups or another seed")
    return splits, groups


class ReviewNormalizer(TransformerMixin, BaseEstimator):
    def fit(self, texts, y=None):
        self.fitted_ = True
        return self

    def transform(self, texts):
        return [normalize_review_text(text)[0] for text in texts]


class TextStatistics(TransformerMixin, BaseEstimator):
    """Numeric features computed solely from text available at prediction time."""

    def fit(self, texts, y=None):
        self.fitted_ = True
        return self

    def transform(self, texts):
        rows = []
        for text in texts:
            words = re.findall(r"\b[^\W_]+(?:['’-][^\W_]+)*\b", text.casefold())
            chars, word_count = max(len(text), 1), max(len(words), 1)
            letters = max(sum(c.isalpha() for c in text), 1)
            sentences = max(len(re.findall(r"[.!?]+", text)), 1)
            rows.append([
                math.log1p(len(text)), math.log1p(len(words)),
                sum(map(len, words)) / word_count, len(set(words)) / word_count,
                sum(c.isupper() for c in text) / letters,
                sum(c.isdigit() for c in text) / chars,
                sum(unicodedata.category(c).startswith("P") for c in text) / chars,
                math.log1p(text.count("!")), math.log1p(text.count("?")),
                math.log1p(sentences), len(words) / sentences,
            ])
        return np.asarray(rows, dtype=np.float32).reshape(-1, len(STATISTIC_NAMES))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(STATISTIC_NAMES, dtype=object)


def make_text_features(max_features: int) -> Pipeline:
    return Pipeline([
        ("normalize", ReviewNormalizer()),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=1.0,
                                 max_features=max_features, sublinear_tf=True,
                                 stop_words=None, dtype=np.float32)),
    ])


def make_statistics_features() -> Pipeline:
    return Pipeline([
        ("normalize", ReviewNormalizer()), ("statistics", TextStatistics()),
        ("scale", StandardScaler()),
    ])


def build_estimators(config: TrainingConfig) -> dict:
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg_l2": LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=2000, tol=1e-3, random_state=config.seed),
        "linear_svc": LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=10000, random_state=config.seed),
        "multinomial_nb": MultinomialNB(alpha=0.5),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=config.boosting_iterations, max_leaf_nodes=31,
            l2_regularization=1.0, class_weight="balanced", early_stopping=False,
            random_state=config.seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=config.trees, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=config.jobs,
            random_state=config.seed,
        ),
    }


def evaluate(estimator, features, truth: np.ndarray) -> tuple[dict, np.ndarray]:
    start = time.perf_counter()
    predictions = estimator.predict(features)
    report = classification_report(truth, predictions, labels=LABELS, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    scores = {
        "accuracy": float(accuracy_score(truth, predictions)),
        "balanced_accuracy": float(np.mean([report[name]["recall"] for name in CLASS_NAMES])),
        "macro_f1": float(f1_score(truth, predictions, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(truth, predictions, labels=LABELS, average="weighted", zero_division=0)),
        "quadratic_kappa": float(cohen_kappa_score(truth, predictions, labels=LABELS, weights="quadratic")),
        "band_mae": float(np.mean(np.abs(truth - predictions))),
        "prediction_seconds": time.perf_counter() - start,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(truth, predictions, labels=LABELS).tolist(),
    }
    if hasattr(estimator, "predict_proba"):
        scores["log_loss"] = float(log_loss(truth, estimator.predict_proba(features), labels=LABELS))
    return scores, predictions


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_benchmark(input_path: Path, output_dir: Path, config: TrainingConfig) -> dict:
    if not config.models or len(set(config.models)) != len(config.models) or set(config.models) - set(MODEL_NAMES):
        raise ValueError("Select unique model names from MODEL_NAMES")
    if min(config.max_features, config.svd_components, config.trees, config.boosting_iterations, config.jobs) < 1:
        raise ValueError("Feature counts, iterations, and jobs must be positive")
    if output_dir.resolve() == input_path.resolve() or output_dir.resolve() in input_path.resolve().parents:
        raise ValueError("The output directory must be separate from the input dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    dataset_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()
    reviews = load_reviews(input_path)
    splits, groups = split_reviews(reviews, config.seed)
    texts = np.asarray([r.text for r in reviews], dtype=object)
    labels = np.asarray([rating_band(r.rating) for r in reviews])
    split_summary = {
        name: {
            "rows": len(indices), "wines": len({reviews[i].wine_id for i in indices}),
            "groups": len(set(groups[indices])),
            "class_counts": {CLASS_NAMES[k]: int(sum(labels[indices] == k)) for k in LABELS},
        }
        for name, indices in splits.items()
    }
    row_splits = {int(i): name for name, indices in splits.items() for i in indices}
    with (output_dir / "split_assignments.jsonl").open("w", encoding="utf-8") as target:
        for i, review in enumerate(reviews):
            target.write(json.dumps({
                "source_line": review.source_line, "wine_id": review.wine_id,
                "review_index": review.review_index, "group": int(groups[i]),
                "text_sha256": hashlib.sha256(canonical_text(review.text).encode()).hexdigest(),
                "split": row_splits[i],
            }) + "\n")
    print(f"Loaded {len(reviews):,} reviews. Splits: {split_summary}", flush=True)

    metadata = {
        "input_file": str(input_path), "input_sha256": dataset_hash,
        "target": TARGET, "class_names": CLASS_NAMES, "config": asdict(config),
        "python_version": platform.python_version(),
        "dependencies": {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")},
        "predictors": ["review_text"],
        "excluded_columns": ["wine_id", "wine_name", "rating", "review_index", "review_rating"],
        "text_statistics": STATISTIC_NAMES,
        "split_policy": "Five stratified group folds: 3 train, 1 validation, 1 test. Wines sharing normalized casefolded review text are joined transitively.",
        "splits": split_summary,
        "selection_metric": "validation macro_f1",
        "hyperparameter_search": "None; fixed reproducible baseline configurations.",
        "feature_fit_policy": "TF-IDF, SVD, and scaling fit on train only for the comparison; final winner refits on train + validation.",
        "confusion_matrix_order": CLASS_NAMES,
    }
    feature_start = time.perf_counter()
    tfidf = make_text_features(config.max_features)
    statistics = make_statistics_features()
    fitted_pipelines = {}
    results = []
    estimators = build_estimators(config)
    with threadpool_limits(limits=config.jobs):
        text_train = tfidf.fit_transform(texts[splits["train"]])
        text_validation = tfidf.transform(texts[splits["validation"]])
        stats_train = statistics.fit_transform(texts[splits["train"]])
        stats_validation = statistics.transform(texts[splits["validation"]])
        representations = {
            "dummy": (statistics, stats_train, stats_validation, "text statistics (ignored by majority classifier)"),
            "logreg_l2": (
                FeatureUnion([("text", tfidf), ("statistics", statistics)]),
                sparse.hstack([text_train, stats_train], format="csr"),
                sparse.hstack([text_validation, stats_validation], format="csr"),
                "TF-IDF + standardized text statistics",
            ),
            "linear_svc": (tfidf, text_train, text_validation, "TF-IDF"),
            "multinomial_nb": (tfidf, text_train, text_validation, "TF-IDF (nonnegative; no SVD)"),
        }
        svd = None
        if set(config.models) & {"hist_gradient_boosting", "random_forest"}:
            components = min(config.svd_components, text_train.shape[0] - 1, text_train.shape[1] - 1)
            if components < 1:
                raise ValueError("Not enough training vocabulary or rows for SVD")
            svd = TruncatedSVD(n_components=components, random_state=config.seed)
            dense_train = np.hstack([svd.fit_transform(text_train), stats_train])
            dense_validation = np.hstack([svd.transform(text_validation), stats_validation])
            dense_features = FeatureUnion([
                ("text_svd", Pipeline([("text", tfidf), ("svd", svd)])),
                ("statistics", statistics),
            ])
            for name in ("hist_gradient_boosting", "random_forest"):
                representations[name] = (dense_features, dense_train, dense_validation, "TF-IDF -> SVD + numeric text statistics")
            metadata["svd_components_used"] = components
            metadata["svd_explained_variance_ratio_sum"] = float(svd.explained_variance_ratio_.sum())
        metadata["tfidf_vocabulary_size"] = text_train.shape[1]
        metadata["shared_feature_fit_seconds"] = time.perf_counter() - feature_start

        for name in config.models:
            features, train_matrix, validation_matrix, description = representations[name]
            estimator = estimators[name]
            fit_start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                estimator.fit(train_matrix, labels[splits["train"]])
            fit_seconds = time.perf_counter() - fit_start
            validation, _ = evaluate(estimator, validation_matrix, labels[splits["validation"]])
            fitted_pipelines[name] = Pipeline([("features", features), ("classifier", estimator)])
            result = {
                "model": name, "features": description,
                "classifier_parameters": estimator.get_params(deep=False),
                "classifier_fit_seconds": fit_seconds,
                "fit_warnings": [str(w.message) for w in caught], "validation": validation,
            }
            results.append(result)
            print(f"{name}: validation macro F1={validation['macro_f1']:.4f}, fit={fit_seconds:.1f}s", flush=True)

        # Select before looking at test labels or calculating any test score.
        winner = max(results, key=lambda r: r["validation"]["macro_f1"])["model"]
        metadata["selected_model"] = winner
        print(f"Selected {winner} using validation macro F1. Evaluating locked test split.", flush=True)
        text_test = tfidf.transform(texts[splits["test"]])
        stats_test = statistics.transform(texts[splits["test"]])
        test_matrices = {
            "dummy": stats_test, "logreg_l2": sparse.hstack([text_test, stats_test], format="csr"),
            "linear_svc": text_test, "multinomial_nb": text_test,
        }
        if svd is not None:
            dense_test = np.hstack([svd.transform(text_test), stats_test])
            test_matrices.update(hist_gradient_boosting=dense_test, random_forest=dense_test)
        predictions = {}
        for result in results:
            name = result["model"]
            result["test"], predictions[name] = evaluate(estimators[name], test_matrices[name], labels[splits["test"]])
            joblib.dump({"pipeline": fitted_pipelines[name], "metadata": {**metadata, "model": name, "trained_on": ["train"]}}, model_dir / f"{name}.joblib", compress=3)

        # Refit only the already-selected winner; keep the test wines untouched.
        final_pipeline = clone(fitted_pipelines[winner])
        final_train = np.sort(np.concatenate([splits["train"], splits["validation"]]))
        final_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            final_pipeline.fit(texts[final_train], labels[final_train])
        final_fit_seconds = time.perf_counter() - final_start
        final_scores, predictions["final_model"] = evaluate(final_pipeline, texts[splits["test"]], labels[splits["test"]])
        metadata["final_model"] = {
            "model": winner, "trained_on": ["train", "validation"], "training_rows": len(final_train),
            "fit_seconds": final_fit_seconds, "fit_warnings": [str(w.message) for w in caught],
            "test": final_scores, "artifact": str(model_dir / "best.joblib"),
        }
        joblib.dump({"pipeline": final_pipeline, "metadata": metadata}, model_dir / "best.joblib", compress=3)

    with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8") as target:
        for offset, idx in enumerate(splits["test"]):
            review = reviews[idx]
            target.write(json.dumps({
                "source_line": review.source_line, "wine_id": review.wine_id,
                "review_index": review.review_index, "review_rating": review.rating,
                "true_band": CLASS_NAMES[labels[idx]],
                "predictions": {name: CLASS_NAMES[values[offset]] for name, values in predictions.items()},
            }) + "\n")
    fields = ["model", "features", "classifier_fit_seconds"]
    metric_names = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "quadratic_kappa", "band_mae")
    fields += [f"{split}_{metric}" for split in ("validation", "test") for metric in metric_names]
    with (output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for result in sorted(results, key=lambda r: r["validation"]["macro_f1"], reverse=True):
            writer.writerow({
                **{key: result[key] for key in ("model", "features", "classifier_fit_seconds")},
                **{f"{split}_{metric}": result[split][metric] for split in ("validation", "test") for metric in metric_names},
            })
    metadata["total_seconds"] = time.perf_counter() - started
    report = {**metadata, "models": results}
    write_json(output_dir / "report.json", report)
    print(f"Final {winner}: test macro F1={final_scores['macro_f1']:.4f}; output: {output_dir}", flush=True)
    return report
