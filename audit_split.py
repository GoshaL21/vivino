"""Audit the official dataset and its train/validation/test split (no training).

Checks that no wine appears in two splits and writes reviews and wines per
rating band per split. Bands are fixed: low < 3, medium 3 to < 4, high >= 4.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wine_training import CLASS_NAMES, load_reviews, rating_band, split_reviews

SPLITS = ("train", "validation", "test")


def audit(input_path: Path, seed: int) -> dict:
    reviews = load_reviews(input_path)
    splits, groups = split_reviews(reviews, seed)
    split_of_row = {int(i): name for name, idx in splits.items() for i in idx}

    wine_splits = defaultdict(set)
    for i, review in enumerate(reviews):
        wine_splits[review.wine_id].add(split_of_row[i])
    wines_in_two_splits = sorted(w for w, s in wine_splits.items() if len(s) > 1)

    wines_per_group = Counter()
    for wine_id, group in {(r.wine_id, int(groups[i])) for i, r in enumerate(reviews)}:
        wines_per_group[group] += 1
    merged = {g: n for g, n in wines_per_group.items() if n > 1}

    by_wine = defaultdict(list)
    for r in reviews:
        by_wine[r.wine_id].append(r.rating)
    wine_split = {w: next(iter(s)) for w, s in wine_splits.items()}

    table = {}
    for name in SPLITS:
        idx = splits[name]
        bands = Counter(rating_band(reviews[i].rating) for i in idx)
        wines_with_band = {k: len({reviews[i].wine_id for i in idx if rating_band(reviews[i].rating) == k}) for k in range(3)}
        wine_ids = [w for w, s in wine_split.items() if s == name]
        mean_band = Counter(rating_band(float(np.mean(by_wine[w]))) for w in wine_ids)
        low_per_wine = Counter(reviews[i].wine_id for i in idx if rating_band(reviews[i].rating) == 0)
        table[name] = {
            "reviews": len(idx),
            "wines": len(wine_ids),
            "reviews_per_band": {CLASS_NAMES[k]: bands[k] for k in range(3)},
            "wines_with_at_least_one_review_in_band": {CLASS_NAMES[k]: wines_with_band[k] for k in range(3)},
            "wines_by_mean_review_rating_band": {CLASS_NAMES[k]: mean_band[k] for k in range(3)},
            "low_reviews_top5_wine_share": round(sum(n for _, n in low_per_wine.most_common(5)) / max(bands[0], 1), 3),
        }

    return {
        "input_file": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "seed": seed,
        "bands": {"low": "1 <= rating < 3", "medium": "3 <= rating < 4", "high": "4 <= rating <= 5"},
        "split_method": "wine_training.split_reviews: StratifiedGroupKFold(5) on review bands, groups = wines "
                        "joined transitively when they share an identical normalized review; folds 2-4 train, 1 validation, 0 test.",
        "rows": len(reviews),
        "wines": len(by_wine),
        "groups": len(wines_per_group),
        "groups_with_several_wines": len(merged),
        "wines_in_multi_wine_groups": sum(merged.values()),
        "largest_group_wines": max(merged.values(), default=1),
        "wines_in_two_splits": wines_in_two_splits,
        "splits": table,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/wine_reviews_flat.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/data_audit/split_counts.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = audit(args.input, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
