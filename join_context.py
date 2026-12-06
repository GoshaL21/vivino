"""Step 1: join raw Vivino review JSON to the official 72,534-review dataset.

The official file (data/wine_reviews_flat.jsonl) carries no review id, so the id is
recovered first: the raw file has the same wines, in the same order, with the same
reviews in the same order as data/wines_with_reviews.jsonl (checked below), and
clean_reviews.py keeps a subsequence of them in order. For each wine, every official
row is matched to the next raw review whose normalized text and rating are equal.
Every raw field is then joined on that review id (raw field `id`).

Outputs (no user ids, aliases or names are written anywhere):
  data/context/review_context.csv     numeric context per official row (gitignored)
  results/context/join_report.json    coverage, missing values, ranges, sanity checks
  results/context/join_report.md

  python join_context.py --raw /path/to/raw_data.ndjson
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from clean_reviews import normalize_review_text
from wine_training import load_reviews, split_reviews

FIELDS = ("rating", "user_ratings_count", "user_ratings_sum",
          "vintage_ratings_count", "vintage_ratings_average", "vintage_wine_id", "vintage_id")
SPLIT_SEED = 42
BUCKETS = ((1, 1, "1"), (2, 4, "2-4"), (5, 19, "5-19"), (20, 99, "20-99"), (100, math.inf, "100+"))


def _get(obj, *path):
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def raw_reviews(raw_path, scraped_path):
    """Yield (wine_id, [raw review dicts]) and check alignment with the scraped file."""
    with open(raw_path, encoding="utf-8") as raw, open(scraped_path, encoding="utf-8") as scraped:
        for line_raw, line_scraped in zip(raw, scraped, strict=True):
            wine, reference = json.loads(line_raw), json.loads(line_scraped)
            reviews = wine["reviews"]
            if wine["wineId"] != reference["wine_id"] or len(reviews) != len(reference["reviews"]) or any(
                    a.get("note") != b["review"] or float(a["rating"]) != float(b["rating"])
                    for a, b in zip(reviews, reference["reviews"])):
                raise RuntimeError(f"Raw file and scraped file disagree for wine {wine['wineId']}")
            yield wine["wineId"], reviews


def match_rows(reviews, raw_by_wine):
    """Map each official row to a raw review dict by in-order matching inside its wine."""
    by_wine = {}
    for i, r in enumerate(reviews):
        by_wine.setdefault(r.wine_id, []).append(i)
    matched, unmatched = {}, []
    for wine_id, rows in by_wine.items():
        candidates = raw_by_wine.get(wine_id, [])
        normalized = [normalize_review_text(c.get("note") or "")[0] for c in candidates]
        position = 0
        for i in sorted(rows, key=lambda i: reviews[i].review_index):
            target, start = reviews[i], position
            while position < len(candidates) and not (
                    normalized[position] == target.text and float(candidates[position]["rating"]) == target.rating):
                position += 1
            if position == len(candidates):
                unmatched.append(i)
                position = start  # leave the cursor where it was for the remaining rows
                continue
            matched[i] = candidates[position]
            position += 1
    return matched, unmatched


def describe(values):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return {"n": 0}
    q = np.percentile(values, [1, 25, 50, 75, 99])
    return {"n": int(len(values)), "min": float(values.min()), "p01": float(q[0]), "p25": float(q[1]),
            "median": float(q[2]), "p75": float(q[3]), "p99": float(q[4]), "max": float(values.max()),
            "mean": float(values.mean())}


def run(raw_path, flat_path, scraped_path, out_csv, out_dir):
    reviews = load_reviews(flat_path)
    splits, groups = split_reviews(reviews, SPLIT_SEED)
    split_of = np.empty(len(reviews), dtype=object)
    for name, idx in splits.items():
        split_of[idx] = name

    # Wine-level leakage check on the existing split.
    wine_splits = {}
    for i, r in enumerate(reviews):
        wine_splits.setdefault(r.wine_id, set()).add(split_of[i])
    wines_in_several_splits = sum(len(s) > 1 for s in wine_splits.values())

    raw_by_wine = dict(raw_reviews(raw_path, scraped_path))
    raw_total = sum(len(v) for v in raw_by_wine.values())
    raw_ids = Counter(c["id"] for v in raw_by_wine.values() for c in v)
    matched, unmatched = match_rows(reviews, raw_by_wine)
    matched_ids = Counter(matched[i]["id"] for i in matched)

    rows, user_of_row = [], {}
    for i, r in enumerate(reviews):
        raw = matched.get(i)
        row = {"row": i, "split": split_of[i], "wine_id": r.wine_id, "review_index": r.review_index,
               "review_id": raw["id"] if raw else None, "target": r.rating}
        for field, path in zip(FIELDS, (("rating",), ("user", "statistics", "ratings_count"),
                                        ("user", "statistics", "ratings_sum"),
                                        ("vintage", "statistics", "ratings_count"),
                                        ("vintage", "statistics", "ratings_average"),
                                        ("vintage", "wine", "id"), ("vintage", "id"))):
            row[field] = _get(raw, *path) if raw else None
        rows.append(row)
        if raw and _get(raw, "user", "id") is not None:
            user_of_row[i] = _get(raw, "user", "id")  # memory only, for unique-reviewer counts

    missing = {f: sum(row[f] is None for row in rows) for f in FIELDS}
    ranges = {f: describe(row[f] for row in rows) for f in FIELDS if f not in ("vintage_wine_id", "vintage_id")}

    # Sanity: user average between 1 and 5 (per unique reviewer, latest snapshot seen).
    user_stats = {}
    for i, uid in user_of_row.items():
        user_stats[uid] = (rows[i]["user_ratings_count"], rows[i]["user_ratings_sum"])
    inconsistent_snapshots = sum(
        1 for i, uid in user_of_row.items()
        if (rows[i]["user_ratings_count"], rows[i]["user_ratings_sum"]) != user_stats[uid])
    user_avg_outside = [c for c, s in user_stats.values() if c and c > 0 and not 1 <= s / c <= 5]
    users_zero_count = sum(1 for c, _ in user_stats.values() if not c)

    # Leave-one-out checks per review.
    loo_outside, loo_rows = 0, 0
    count_zero_rows = 0
    for row in rows:
        c, s, y = row["user_ratings_count"], row["user_ratings_sum"], row["rating"]
        if c is None or s is None:
            continue
        if c < 1:
            count_zero_rows += 1
            continue
        if c > 1:
            loo_rows += 1
            loo = (s - y) / (c - 1)
            if not 1 - 1e-6 <= loo <= 5 + 1e-6:
                loo_outside += 1

    vintage_avg_zero = sum(1 for row in rows if row["vintage_ratings_average"] in (0, 0.0))
    vintage_count_le1 = sum(1 for row in rows if row["vintage_ratings_count"] is not None and row["vintage_ratings_count"] <= 1)
    wine_id_mismatch = sum(1 for row in rows if row["vintage_wine_id"] is not None and row["vintage_wine_id"] != row["wine_id"])
    rating_mismatch = sum(1 for row in rows if row["rating"] is not None and float(row["rating"]) != row["target"])

    def bucket_of(count):
        for low, high, name in BUCKETS:
            if low <= count <= high:
                return name
        return "0 or missing"

    reviewers_per_bucket = Counter(bucket_of(c or 0) for c, _ in user_stats.values())
    reviews_per_bucket = Counter(bucket_of(row["user_ratings_count"] or 0) for row in rows)

    # Reviewer overlap across the wine-level split (aggregate only).
    users_by_split = {name: {user_of_row[i] for i in idx if i in user_of_row} for name, idx in splits.items()}
    overlap = {
        name: {"reviews": len(idx),
               "reviews_whose_author_also_wrote_a_train_review": int(sum(
                   1 for i in idx if user_of_row.get(i) in users_by_split["train"]))}
        for name, idx in splits.items() if name != "train"}

    reviews_per_user = Counter(user_of_row.values())
    report = {
        "official_file": str(flat_path),
        "official_sha256": hashlib.sha256(Path(flat_path).read_bytes()).hexdigest(),
        "raw_file_sha256": hashlib.sha256(Path(raw_path).read_bytes()).hexdigest(),
        "id_recovery": "official rows carry no review id; recovered by in-order matching of normalized text + rating "
                       "within each wine against the raw file, which is aligned 1:1 with data/wines_with_reviews.jsonl",
        "split": {"seed": SPLIT_SEED, "rows": {k: int(len(v)) for k, v in splits.items()},
                  "wines": {k: len({reviews[i].wine_id for i in v}) for k, v in splits.items()},
                  "wines_in_more_than_one_split": wines_in_several_splits},
        "raw_reviews": raw_total, "raw_unique_ids": len(raw_ids),
        "official_rows": len(reviews), "matched": len(matched), "unmatched": len(unmatched),
        "coverage": len(matched) / len(reviews),
        "official_rows_sharing_a_review_id": sum(n - 1 for n in matched_ids.values() if n > 1),
        "raw_rating_differs_from_target": rating_mismatch,
        "vintage_wine_id_differs_from_wine_id": wine_id_mismatch,
        "missing_per_field": missing,
        "ranges": ranges,
        "unique_reviewers": len(user_stats),
        "reviews_per_reviewer_in_dataset": describe(reviews_per_user.values()),
        "reviewers_with_inconsistent_snapshot_across_reviews": inconsistent_snapshots,
        "sanity_user_average_in_1_5": {"reviewers_checked": len(user_stats) - users_zero_count,
                                       "reviewers_outside": len(user_avg_outside),
                                       "reviewers_with_count_0": users_zero_count},
        "sanity_leave_one_out": {"rows_with_count_gt_1": loo_rows, "rows_loo_mean_outside_1_5": loo_outside,
                                 "rows_with_count_lt_1": count_zero_rows},
        "vintage_rows_average_zero": vintage_avg_zero,
        "vintage_rows_count_le_1": vintage_count_le1,
        "reviewer_ratings_count_buckets": {
            "reviewers": {name: reviewers_per_bucket.get(name, 0) for *_, name in BUCKETS},
            "reviews": {name: reviews_per_bucket.get(name, 0) for *_, name in BUCKETS},
            "zero_or_missing": {"reviewers": reviewers_per_bucket.get("0 or missing", 0),
                                "reviews": reviews_per_bucket.get("0 or missing", 0)}},
        "reviewer_overlap_with_train": overlap,
    }

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = ["row", "split", "wine_id", "review_index", "review_id", "target", *FIELDS]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "join_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "join_report.md").write_text(markdown(report))
    return report


def markdown(r):
    lines = ["# Step 1: join report", "",
             f"- Official rows: {r['official_rows']:,}; matched: {r['matched']:,}; unmatched: {r['unmatched']:,} "
             f"(coverage {r['coverage']:.2%}).",
             f"- Review id recovery: {r['id_recovery']}.",
             f"- Official rows sharing a review id: {r['official_rows_sharing_a_review_id']}; "
             f"raw rating differs from target: {r['raw_rating_differs_from_target']}; "
             f"vintage.wine.id differs from wine_id: {r['vintage_wine_id_differs_from_wine_id']}.",
             f"- Split (seed {r['split']['seed']}): rows {r['split']['rows']}, wines {r['split']['wines']}; "
             f"wines in more than one split: **{r['split']['wines_in_more_than_one_split']}**.", "",
             "## Missing values per field", "", "| Field | Missing |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in r["missing_per_field"].items()]
    lines += ["", "## Ranges", "", "| Field | min | p1 | median | p99 | max | mean |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, d in r["ranges"].items():
        lines.append(f"| {k} | {d['min']:g} | {d['p01']:g} | {d['median']:g} | {d['p99']:g} | {d['max']:g} | {d['mean']:.3f} |")
    s, l = r["sanity_user_average_in_1_5"], r["sanity_leave_one_out"]
    lines += ["", "## Sanity checks", "",
              f"- Unique reviewers: {r['unique_reviewers']:,}. Reviewers whose ratings_sum / ratings_count is outside [1, 5]: "
              f"**{s['reviewers_outside']}** of {s['reviewers_checked']:,} (reviewers with count 0: {s['reviewers_with_count_0']}).",
              f"- Leave-one-out mean (ratings_sum - rating) / (ratings_count - 1) outside [1, 5]: "
              f"{l['rows_loo_mean_outside_1_5']} of {l['rows_with_count_gt_1']:,} rows; rows with ratings_count < 1: {l['rows_with_count_lt_1']}.",
              f"- Reviewers whose snapshot differs between their reviews: {r['reviewers_with_inconsistent_snapshot_across_reviews']}.",
              f"- Vintage rows with ratings_average = 0: {r['vintage_rows_average_zero']}; with ratings_count <= 1: {r['vintage_rows_count_le_1']}.",
              "", "## Reviewer ratings_count buckets", "", "| ratings_count | Reviewers | Reviews |", "|---|---:|---:|"]
    b = r["reviewer_ratings_count_buckets"]
    lines += [f"| {k} | {b['reviewers'][k]:,} | {b['reviews'][k]:,} |" for k in b["reviewers"]]
    lines.append(f"| 0 or missing | {b['zero_or_missing']['reviewers']:,} | {b['zero_or_missing']['reviews']:,} |")
    lines += ["", "## Reviewer overlap across the wine-level split", ""]
    for name, o in r["reviewer_overlap_with_train"].items():
        lines.append(f"- {name}: {o['reviews_whose_author_also_wrote_a_train_review']:,} of {o['reviews']:,} reviews "
                     f"are by a reviewer who also has a review in train.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="raw Vivino ndjson (not committed)")
    parser.add_argument("--flat", type=Path, default=Path("data/wine_reviews_flat.jsonl"))
    parser.add_argument("--scraped", type=Path, default=Path("data/wines_with_reviews.jsonl"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/context/review_context.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/context"))
    args = parser.parse_args()
    report = run(args.raw, args.flat, args.scraped, args.out_csv, args.out_dir)
    print((args.out_dir / "join_report.md").read_text())
