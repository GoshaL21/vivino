"""Controlled feature/imbalance experiments with grouped development CV."""

import csv
import hashlib
import json
import math
import re
import time
import warnings
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from clean_reviews import normalize_review_text
from wine_regression import regression_metrics
from wine_training import (
    CLASS_NAMES, ReviewNormalizer, TextStatistics, canonical_text, evaluate,
    load_reviews, rating_band, split_reviews, write_json,
)


SCORE_PATTERNS = (
    r"\b\d{1,3}(?:[.,]\d+)?\s*/\s*(?:5|10|100)\b",
    r"\b\d{1,3}(?:[.,]\d+)?\s*(?:stars?|points?|pts)\b",
    r"\b(?:rating|rated|score|scored)\s*(?:of|is|[:=])?\s*\d{1,3}(?:[.,]\d+)?\b",
)
SCORES = re.compile("|".join(SCORE_PATTERNS), re.IGNORECASE)


class StudyPreparation(TransformerMixin, BaseEstimator):
    """Optional feature-only preparation; stored reviews and labels stay intact."""

    def __init__(self, enabled=False):
        self.enabled = enabled

    def fit(self, texts, y=None):
        self.fitted_ = True
        return self

    def transform(self, texts):
        if not self.enabled:
            return list(texts)
        output = []
        for text in texts:
            text = text.replace("’", "'")
            text = re.sub(r"\bcan't\b", "can not", text, flags=re.I)
            text = re.sub(r"\bwon't\b", "will not", text, flags=re.I)
            text = re.sub(r"\bshan't\b", "shall not", text, flags=re.I)
            text = re.sub(r"\b(\w+)n't\b", r"\1 not", text, flags=re.I)
            output.append(" ".join(SCORES.sub(" explicit_score ", text).split()))
        return output


def training_weights(labels, power):
    """Fold-local inverse-frequency weights, softened by power and mean-normalized."""
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    by_class = {k: (len(labels) / (len(classes) * n)) ** power for k, n in zip(classes, counts)}
    weights = np.asarray([by_class[k] for k in labels], dtype=float)
    return weights / weights.mean()


class WeightedLinearClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, power=1.0, kind="logreg", seed=42):
        self.C, self.power, self.kind, self.seed = C, power, kind, seed

    def fit(self, features, labels):
        if self.kind == "logreg":
            self.model_ = LogisticRegression(C=self.C, l1_ratio=0.0, solver="lbfgs", max_iter=2000, tol=1e-3, random_state=self.seed)
        else:
            self.model_ = LinearSVC(C=self.C, dual="auto", max_iter=10000, random_state=self.seed)
        self.model_.fit(features, labels, sample_weight=training_weights(labels, self.power))
        self.classes_ = self.model_.classes_
        return self

    def predict(self, features):
        check_is_fitted(self, "model_")
        return self.model_.predict(features)

    def decision_function(self, features):
        return self.model_.decision_function(features)

    @available_if(lambda self: self.kind == "logreg")
    def predict_proba(self, features):
        return self.model_.predict_proba(features)


class WeightedRatingRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, alpha=10.0, power=0.0):
        self.alpha, self.power = alpha, power

    def fit(self, features, target):
        bands = [rating_band(float(y)) for y in target]
        self.model_ = Ridge(alpha=self.alpha, solver="lsqr", tol=1e-4, max_iter=5000)
        self.model_.fit(features, target, sample_weight=training_weights(bands, self.power))
        return self

    def predict(self, features):
        check_is_fitted(self, "model_")
        return np.clip(self.model_.predict(features), 1.0, 5.0)


class RobustRatingRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, kind="svr", C=1.0, epsilon=0.0, loss="absolute_error", power=0.0, seed=42):
        self.kind, self.C, self.epsilon = kind, C, epsilon
        self.loss, self.power, self.seed = loss, power, seed

    def fit(self, features, target):
        bands = [rating_band(float(y)) for y in target]
        if self.kind == "svr":
            self.model_ = LinearSVR(C=self.C, epsilon=self.epsilon, dual="auto", max_iter=20000, random_state=self.seed)
        else:
            self.model_ = HistGradientBoostingRegressor(loss=self.loss, max_iter=150, max_leaf_nodes=15,
                l2_regularization=1.0, max_bins=128, early_stopping=False, random_state=self.seed)
        self.model_.fit(features, target, sample_weight=training_weights(bands,self.power))
        return self

    def predict(self, features):
        check_is_fitted(self,"model_")
        return np.clip(self.model_.predict(features),1.,5.)


class NBLinearClassifier(ClassifierMixin, BaseEstimator):
    """Binary NB log-count-ratio features followed by a linear SVM (Wang/Manning)."""

    def __init__(self, C=1.0, balanced=True, seed=42):
        self.C, self.balanced, self.seed = C, balanced, seed

    def fit(self, features, labels):
        labels = np.asarray(labels)
        self.classes_ = np.unique(labels)
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError("The NB-ratio base estimator requires binary 0/1 labels")
        positive = np.asarray(features[labels == 1].sum(axis=0)).ravel() + 1.0
        negative = np.asarray(features[labels == 0].sum(axis=0)).ravel() + 1.0
        self.log_ratio_ = np.log(positive / positive.sum()) - np.log(negative / negative.sum())
        self.model_ = LinearSVC(C=self.C, class_weight="balanced" if self.balanced else None,
                              dual="auto", max_iter=10000, random_state=self.seed)
        self.model_.fit(features.multiply(self.log_ratio_).tocsr(), labels)
        return self

    def decision_function(self, features):
        check_is_fitted(self, "model_")
        return self.model_.decision_function(features.multiply(self.log_ratio_).tocsr())

    def predict(self, features):
        return (self.decision_function(features) >= 0).astype(int)


@dataclass(frozen=True)
class StudyConfig:
    seed: int = 42
    folds: int = 4
    word_features: int = 40000
    char_features: int = 60000
    jobs: int = 4
    embedding_model_dir: str | None = None
    embedding_cache_dir: str | None = None
    semantic_only: bool = False
    robust_only: bool = False


def study_candidates(semantic_only=False, robust_only=False):
    specs = [
        {"name": "majority", "task": "classification", "features": "word", "kind": "dummy"},
        {"name": "median", "task": "regression", "features": "word", "kind": "dummy"},
    ]
    def add(name, task, features, kind, **parameters):
        specs.append(dict(name=name, task=task, features=features, kind=kind, **parameters))
    add("baseline_logreg_stats", "classification", "word_stats", "logreg", C=1.0, power=1.0)
    add("logreg_word", "classification", "word", "logreg", C=1.0, power=1.0)
    for c in (0.3, 1.0, 3.0):
        add(f"logreg_char_C{c}", "classification", "word_char", "logreg", C=c, power=1.0)
    add("logreg_char_soft", "classification", "word_char", "logreg", C=1.0, power=0.5)
    for power in (0.5, 1.0):
        add(f"logreg_prepared_p{power}", "classification", "prepared", "logreg", C=1.0, power=power)
    add("svc_char", "classification", "word_char", "svc", C=1.0, power=1.0)
    for alpha in (0.1, 1.0):
        add(f"complement_nb_a{alpha}", "classification", "word", "complement_nb", alpha=alpha)
    for balanced in (False, True):
        add(f"nb_svm_balanced{balanced}", "classification", "word", "nb_svm", C=1.0, balanced=balanced)
    add("baseline_ridge", "regression", "word", "ridge", alpha=10.0, power=0.0)
    add("ridge_char_a1", "regression", "word_char", "ridge", alpha=1.0, power=0.0)
    for features in ("word_char", "prepared"):
        for power in (0.0, 0.5, 1.0):
            add(f"ridge_{features}_p{power}", "regression", features, "ridge", alpha=10.0, power=power)
    if robust_only:
        specs = [s for s in specs if s['name'] in ('majority', 'median', 'baseline_logreg_stats', 'baseline_ridge')]
        for features in ('word','word_char'):
            for c in (0.1,1.0):
                add(f'svr_{features}_C{c}','regression',features,'svr',C=c,epsilon=0.)
        add('svr_char_epsilon01','regression','word_char','svr',C=1.,epsilon=.1)
        for loss in ('squared_error','absolute_error'):
            add(f'semantic_boost_{loss}','regression','embeddings','hist_reg',loss=loss,power=0.)
        add('semantic_boost_balanced','regression','embeddings','hist_reg',loss='absolute_error',power=1.)
    elif semantic_only:
        specs = [s for s in specs if s['name'] in ('majority', 'median', 'baseline_logreg_stats', 'baseline_ridge')]
        for c in (0.3, 1.0, 3.0):
            for power in (0.5, 1.0):
                add(f"semantic_logreg_C{c}_p{power}", "classification", "embeddings", "logreg", C=c, power=power)
        for alpha in (1.0, 10.0, 100.0):
            add(f"semantic_ridge_a{alpha}", "regression", "embeddings", "ridge", alpha=alpha, power=0.0)
        for power in (0.5, 1.0):
            add(f"semantic_ridge_weighted_p{power}", "regression", "embeddings", "ridge", alpha=10.0, power=power)
    return specs


def make_study_features(preset, config):
    if preset == "embeddings":
        from semantic_features import FrozenSentenceEncoder
        return FrozenSentenceEncoder(config.embedding_model_dir, config.embedding_cache_dir, threads=config.jobs)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=config.word_features,
                          sublinear_tf=True, stop_words=None, dtype=np.float32)
    if preset == "word":
        vectorize = word
    elif preset == "word_stats":
        vectorize = FeatureUnion([
            ("word", word), ("statistics", Pipeline([("counts", TextStatistics()), ("scale", StandardScaler())])),
        ])
    else:
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                              max_features=config.char_features, sublinear_tf=True, dtype=np.float32)
        vectorize = Pipeline([
            ("union", FeatureUnion([("word", word), ("char", char)], transformer_weights={"word": 1.0, "char": 0.5})),
            ("norm", Normalizer()),
        ])
    return Pipeline([("normalize", ReviewNormalizer()), ("prepare", StudyPreparation(preset == "prepared")),
                     ("vectorize", vectorize)])


def make_study_estimator(spec, seed):
    kind = spec["kind"]
    if kind == "dummy":
        return DummyClassifier(strategy="most_frequent") if spec["task"] == "classification" else DummyRegressor(strategy="median")
    if kind in ("logreg", "svc"):
        return WeightedLinearClassifier(C=spec["C"], power=spec["power"], kind=kind, seed=seed)
    if kind == "complement_nb":
        return ComplementNB(alpha=spec["alpha"])
    if kind == "nb_svm":
        return OneVsRestClassifier(NBLinearClassifier(C=spec["C"], balanced=spec["balanced"], seed=seed), n_jobs=1)
    if kind in ('svr','hist_reg'):
        return RobustRatingRegressor(kind='svr' if kind=='svr' else 'hist', C=spec.get('C',1.),
            epsilon=spec.get('epsilon',0.),loss=spec.get('loss','absolute_error'),power=spec.get('power',0.),seed=seed)
    return WeightedRatingRegressor(alpha=spec["alpha"], power=spec["power"])


def score_predictions(task, truth, estimator, features):
    if task == "classification":
        return evaluate(estimator, features, truth)
    predictions = estimator.predict(features)
    return regression_metrics(truth, predictions), predictions


def development_folds(reviews, seed, n_splits):
    original, groups = split_reviews(reviews, seed)
    development = np.sort(np.concatenate([original["train"], original["validation"]]))
    bands = np.asarray([rating_band(r.rating) for r in reviews])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + 1)
    folds = []
    for train, validation in splitter.split(development, bands[development], groups[development]):
        train, validation = development[train], development[validation]
        if set(groups[train]) & set(groups[validation]) or set(groups[validation]) & set(groups[original["test"]]):
            raise RuntimeError("Groups overlap across CV/held-out splits")
        if set(bands[train]) != {0, 1, 2} or set(bands[validation]) != {0, 1, 2}:
            raise ValueError("Each development fold must contain all rating bands")
        folds.append((train, validation))
    return original, development, groups, folds


def run_study(input_path: Path, output_dir: Path, config: StudyConfig):
    if config.folds < 2 or min(config.word_features, config.char_features, config.jobs) < 1:
        raise ValueError("Use at least two folds and positive feature/thread counts")
    if output_dir.resolve() == input_path.resolve() or output_dir.resolve() in input_path.resolve().parents:
        raise ValueError("The study output must be separate from the input dataset")
    if (output_dir / "report.json").exists() and json.loads((output_dir / "report.json").read_text()).get("task") != "experiments":
        raise ValueError("Choose a separate directory for experiments")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    started = time.perf_counter()
    reviews = load_reviews(input_path)
    original, development, groups, folds = development_folds(reviews, config.seed, config.folds)
    texts = np.asarray([r.text for r in reviews], dtype=object)
    ratings = np.asarray([r.rating for r in reviews])
    bands = np.asarray([rating_band(r.rating) for r in reviews])
    if config.semantic_only and config.robust_only:
        raise ValueError('Choose either semantic-only or robust-only')
    specs = study_candidates(config.semantic_only, config.robust_only)
    if (config.semantic_only or config.robust_only) and not config.embedding_model_dir:
        raise ValueError("Semantic experiments require an embedding model directory")
    if config.semantic_only or config.robust_only:
        from semantic_features import prepare_embedding_cache
        model_dir = str(Path(config.embedding_model_dir).resolve())
        cache_dir = str(Path(config.embedding_cache_dir or output_dir / "embedding_cache").resolve())
        config = StudyConfig(**{**asdict(config), "embedding_model_dir": model_dir, "embedding_cache_dir": cache_dir})
        # A frozen pretrained encoder is not fitted to any review or rating.
        # Cache its deterministic outputs once; supervised fitting remains fold-local.
        prepare_embedding_cache(texts, model_dir, cache_dir, config.jobs)
    results = {s["name"]: {"specification": s, "folds": []} for s in specs}
    oof = {s["name"]: np.full(len(reviews), np.nan) for s in specs}
    fold_assignments = {int(idx): n for n, (_, validation) in enumerate(folds) for idx in validation}
    protocol = {
        "task": "experiments", "input_file": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(), "config": asdict(config),
        "dependencies": {n: version(n) for n in ("scikit-learn", "numpy", "scipy", "joblib")},
        "candidates": specs, "development_rows": len(development), "held_out_rows": len(original["test"]),
        "predictors": ["review_text"], "excluded_columns": ["wine_id", "wine_name", "rating", "review_index", "review_rating"],
        "selection_rules": {"best_classification": "maximum mean fold macro_f1",
                            "best_regression": "minimum mean fold mae",
                            "best_balanced_regression": "minimum mean fold macro_band_mae"},
        "preparation": "Feature-only: optional contraction expansion and masking explicitly written scores. Numeric labels and source records are unchanged.",
        "validation_policy": "Grouped development CV, fitting all feature transforms and label-derived weights separately inside each training fold. Original held-out test groups are excluded from selection.",
        "folds": [{"fold": n, "train_rows": len(train), "validation_rows": len(validation),
                   "train_classes": np.bincount(bands[train], minlength=3).tolist(),
                   "validation_classes": np.bincount(bands[validation], minlength=3).tolist()}
                  for n, (train, validation) in enumerate(folds)],
    }
    if config.semantic_only or config.robust_only:
        protocol["encoder"] = json.loads((Path(config.embedding_model_dir) / "encoder.json").read_text())
        protocol["encoder_policy"] = "Frozen public pretrained encoder; no fine-tuning, vocabulary fitting, or label access. Deterministic encodings are cached for all rows. Supervised models and class weights fit only inside training folds."
    write_json(output_dir / "protocol.json", protocol)
    with (output_dir / "cv_assignments.jsonl").open("w") as target:
        for idx, review in enumerate(reviews):
            target.write(json.dumps({"source_line": review.source_line, "wine_id": review.wine_id,
                                     "group": int(groups[idx]), "development_fold": fold_assignments.get(idx),
                                     "split": "development" if idx in fold_assignments else "test"}) + "\n")
    print(f"Study: {len(specs)} candidates, {config.folds} grouped folds, {len(development):,} development reviews; {len(original['test']):,} test reviews reserved.", flush=True)
    with threadpool_limits(limits=config.jobs):
        for number, (train, validation) in enumerate(folds):
            for preset in dict.fromkeys(s["features"] for s in specs):
                feature_start = time.perf_counter()
                features = make_study_features(preset, config)
                x_train = features.fit_transform(texts[train])
                x_validation = features.transform(texts[validation])
                print(f"Fold {number + 1}/{config.folds}: {preset}, {x_train.shape[1]:,} features, prepared in {time.perf_counter()-feature_start:.1f}s", flush=True)
                for spec in (s for s in specs if s["features"] == preset):
                    estimator = make_study_estimator(spec, config.seed)
                    target = bands if spec["task"] == "classification" else ratings
                    fit_start = time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        estimator.fit(x_train, target[train])
                    scores, predictions = score_predictions(spec["task"], target[validation], estimator, x_validation)
                    results[spec["name"]]["folds"].append({"fold": number, "scores": scores,
                        "seconds": time.perf_counter() - fit_start, "warnings": [str(w.message) for w in caught]})
                    oof[spec["name"]][validation] = predictions
                    key = "macro_f1" if spec["task"] == "classification" else "mae"
                    print(f"  {spec['name']}: {key}={scores[key]:.4f}", flush=True)
                del x_train, x_validation, features
            # Save completed folds so a long experiment remains inspectable.
            write_json(output_dir / "cv_progress.json", list(results.values()))

        for result in results.values():
            task = result["specification"]["task"]
            keys = ("macro_f1", "balanced_accuracy", "accuracy") if task == "classification" else ("mae", "rmse", "macro_band_mae", "band_macro_f1")
            result["cv_mean"] = {k: float(np.mean([r["scores"][k] for r in result["folds"]])) for k in keys}
            result["cv_std"] = {k: float(np.std([r["scores"][k] for r in result["folds"]], ddof=1)) for k in keys}
        classifiers = [r for r in results.values() if r["specification"]["task"] == "classification"]
        regressors = [r for r in results.values() if r["specification"]["task"] == "regression"]
        choices = {
            "best_classification": max(classifiers, key=lambda r: r["cv_mean"]["macro_f1"])["specification"]["name"],
            "best_regression": min(regressors, key=lambda r: r["cv_mean"]["mae"])["specification"]["name"],
            "best_balanced_regression": min(regressors, key=lambda r: r["cv_mean"]["macro_band_mae"])["specification"]["name"],
            "baseline_classification": "baseline_logreg_stats", "baseline_regression": "baseline_ridge",
        }
        write_json(output_dir / "selections_before_test.json", choices)
        write_json(output_dir / "cv_results.json", list(results.values()))
        print(f"Locked CV selections: {choices}", flush=True)
        # Test labels are used only after all objective-specific choices are fixed.
        test_results, test_predictions, fitted = {}, {}, {}
        for role, name in choices.items():
            if name not in fitted:
                spec = results[name]["specification"]
                pipeline = Pipeline([("features", make_study_features(spec["features"], config)),
                                     ("estimator", make_study_estimator(spec, config.seed))])
                target = bands if spec["task"] == "classification" else ratings
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    pipeline.fit(texts[development], target[development])
                scores, predictions = score_predictions(spec["task"], target[original["test"]], pipeline, texts[original["test"]])
                fitted[name] = pipeline, scores, predictions, [str(w.message) for w in caught]
            pipeline, scores, predictions, fit_warnings = fitted[name]
            task = results[name]["specification"]["task"]
            test_results[role] = {"candidate": name, "task": task, "scores": scores, "fit_warnings": fit_warnings}
            test_predictions[role] = predictions
            joblib.dump({"pipeline": pipeline, "metadata": {"task": task, "study": protocol, "role": role,
                         "candidate": name, "trained_on": "development only", "test_scores": scores}},
                        output_dir / "models" / f"{role}.joblib", compress=3)
            print(f"Test {role} ({name}): {scores.get('macro_f1', scores.get('mae')):.4f}", flush=True)

    with (output_dir / "test_predictions.jsonl").open("w") as output:
        for offset, idx in enumerate(original["test"]):
            output.write(json.dumps({"source_line": reviews[idx].source_line, "group": int(groups[idx]),
                                     "review_rating": reviews[idx].rating,
                                     "predictions": {name: float(p[offset]) for name, p in test_predictions.items()}}) + "\n")
    with (output_dir / "oof_predictions.jsonl").open("w") as output:
        for idx in development:
            output.write(json.dumps({"source_line": reviews[idx].source_line, "fold": fold_assignments[int(idx)],
                                     "review_rating": reviews[idx].rating,
                                     "predictions": {name: float(p[idx]) for name, p in oof.items()}}) + "\n")
    columns = ["candidate", "task", "features", "cv_macro_f1", "cv_mae", "cv_macro_band_mae", "cv_std_primary"]
    with (output_dir / "cv_metrics.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns); writer.writeheader()
        for name, result in results.items():
            spec = result["specification"]
            writer.writerow({"candidate": name, "task": spec["task"], "features": spec["features"],
                             "cv_std_primary": result["cv_std"]["macro_f1" if spec["task"] == "classification" else "mae"],
                             **{f"cv_{k}": result["cv_mean"].get(k) for k in ("macro_f1", "mae", "macro_band_mae")}})
    report = {**protocol, "selections": choices, "cv_results": list(results.values()),
              "test_results": test_results, "total_seconds": time.perf_counter() - started}
    write_json(output_dir / "report.json", report)
    return report
