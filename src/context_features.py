"""Reviewer and wine context features for review-rating prediction.

Every feature removes the review being predicted from the statistic it is built
from (leave-one-out), because Vivino's user and vintage totals were scraped after
the review was posted and therefore already contain its rating (the target).

Reviewer group (numbers only, no identifiers):
    n_other          = ratings_count - 1
    loo_mean         = (ratings_sum - rating) / n_other               (undefined if n_other == 0)
    user_mean        = (n_other * loo_mean + k * mu) / (n_other + k)  (= mu if n_other == 0)
    user_log_n       = log1p(n_other)
    is_new_reviewer  = n_other < 5

Wine group (metadata, vintage level):
    wine_loo_mean    = (avg * count - rating) / (count - 1)  if count > 1, else mu
    wine_log_n       = log1p(count)

Wine group, tree-model variant (vintage-constant, used only by the HGB stack):
    wine_display_mean = the vintage average as displayed at scrape time (mu where Vivino hides
                        it, i.e. fewer than 25 ratings), wine_log_n as above.
    Leave-one-out values differ between reviews of the same vintage only by -rating / (count - 1),
    so a flexible model that can tell vintages apart decodes the target from them (validation R²
    0.82 with HGB on the wine LOO features alone, vs 0.07 for Ridge). A value that is constant
    within a vintage cannot carry that signal. It still contains the review itself with weight
    1 / count <= 4%.

mu is the mean review rating of the training split only.
"""

from __future__ import annotations

import numpy as np

REVIEWER_COLUMNS = ("user_mean", "user_log_n", "is_new_reviewer")
WINE_COLUMNS = ("wine_loo_mean", "wine_log_n")
WINE_DISPLAY_COLUMNS = ("wine_display_mean", "wine_log_n")
NEW_REVIEWER_THRESHOLD = 5
K_GRID = (2, 5, 10, 20)


def train_mean(ratings, split, train_label="train") -> float:
    """Global prior mu: mean rating over the rows whose split is `train_label` only."""
    ratings = np.asarray(ratings, dtype=float)
    mask = np.asarray(split) == train_label
    if not mask.any():
        raise ValueError("No training rows to compute mu from")
    return float(ratings[mask].mean())


def leave_one_out_user(ratings_count, ratings_sum, rating) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_other, loo_mean). loo_mean is NaN where n_other == 0.

    Counts below 1 cannot contain the review itself; they are treated as n_other = 0.
    """
    count = np.asarray(ratings_count, dtype=float)
    total = np.asarray(ratings_sum, dtype=float)
    rating = np.asarray(rating, dtype=float)
    n_other = np.maximum(count - 1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        loo_mean = np.where(n_other > 0, (total - rating) / np.where(n_other > 0, n_other, 1), np.nan)
    return n_other, loo_mean


def shrink(n_other, loo_mean, mu: float, k: float) -> np.ndarray:
    """Shrink the leave-one-out mean toward mu with pseudo-count k; mu where n_other == 0."""
    if k <= 0:
        raise ValueError("k must be positive")
    n_other = np.asarray(n_other, dtype=float)
    loo_mean = np.asarray(loo_mean, dtype=float)
    safe = np.where(n_other > 0, loo_mean, 0.0)
    return np.where(n_other > 0, (n_other * safe + k * mu) / (n_other + k), mu)


def reviewer_features(ratings_count, ratings_sum, rating, mu: float, k: float) -> dict[str, np.ndarray]:
    n_other, loo_mean = leave_one_out_user(ratings_count, ratings_sum, rating)
    return {
        "user_mean": shrink(n_other, loo_mean, mu, k),
        "user_log_n": np.log1p(n_other),
        "is_new_reviewer": (n_other < NEW_REVIEWER_THRESHOLD).astype(float),
        "n_other": n_other,
    }


def wine_features(vintage_count, vintage_average, rating, mu: float) -> dict[str, np.ndarray]:
    """Leave-one-out vintage average; mu where count <= 1 or the average is missing."""
    count = np.asarray(vintage_count, dtype=float)
    average = np.asarray(vintage_average, dtype=float)
    rating = np.asarray(rating, dtype=float)
    usable = (count > 1) & np.isfinite(average) & (average > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (average * count - rating) / np.where(usable, count - 1, 1)
    return {
        "wine_loo_mean": np.where(usable, loo, mu),
        "wine_log_n": np.log1p(np.where(np.isfinite(count), np.maximum(count, 0), 0)),
    }


def wine_display_features(vintage_count, vintage_average, mu: float) -> dict[str, np.ndarray]:
    """Vintage-constant wine features (no per-review term): displayed average, mu if hidden."""
    count = np.asarray(vintage_count, dtype=float)
    average = np.asarray(vintage_average, dtype=float)
    shown = np.isfinite(average) & (average > 0)
    return {"wine_display_mean": np.where(shown, average, mu),
            "wine_log_n": np.log1p(np.where(np.isfinite(count), np.maximum(count, 0), 0))}


def context_matrix(frame, mu: float, k: float, groups=("reviewer", "wine")) -> np.ndarray:
    """Numeric context columns for the requested groups, in a fixed order.

    `frame` needs columns rating, user_ratings_count, user_ratings_sum,
    vintage_ratings_count, vintage_ratings_average.
    """
    columns = []
    if "reviewer" in groups:
        r = reviewer_features(frame["user_ratings_count"], frame["user_ratings_sum"], frame["rating"], mu, k)
        columns += [r[c] for c in REVIEWER_COLUMNS]
    if "wine" in groups:
        w = wine_features(frame["vintage_ratings_count"], frame["vintage_ratings_average"], frame["rating"], mu)
        columns += [w[c] for c in WINE_COLUMNS]
    if "wine_display" in groups:
        w = wine_display_features(frame["vintage_ratings_count"], frame["vintage_ratings_average"], mu)
        columns += [w[c] for c in WINE_DISPLAY_COLUMNS]
    if not columns:
        raise ValueError("Choose at least one feature group")
    return np.column_stack(columns).astype(float)


def column_names(groups=("reviewer", "wine")) -> list[str]:
    return ((list(REVIEWER_COLUMNS) if "reviewer" in groups else []) + (list(WINE_COLUMNS) if "wine" in groups else [])
            + (list(WINE_DISPLAY_COLUMNS) if "wine_display" in groups else []))
