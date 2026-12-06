# Step 1: join report

- Official rows: 72,534; matched: 72,534; unmatched: 0 (coverage 100.00%).
- Review id recovery: official rows carry no review id; recovered by in-order matching of normalized text + rating within each wine against the raw file, which is aligned 1:1 with data/wines_with_reviews.jsonl.
- Official rows sharing a review id: 0; raw rating differs from target: 0; vintage.wine.id differs from wine_id: 0.
- Split (seed 42): rows {'train': 43521, 'validation': 14508, 'test': 14505}, wines {'train': 599, 'validation': 197, 'test': 198}; wines in more than one split: **0**.

## Missing values per field

| Field | Missing |
|---|---:|
| rating | 0 |
| user_ratings_count | 0 |
| user_ratings_sum | 0 |
| vintage_ratings_count | 0 |
| vintage_ratings_average | 0 |
| vintage_wine_id | 0 |
| vintage_id | 0 |

## Ranges

| Field | min | p1 | median | p99 | max | mean |
|---|---:|---:|---:|---:|---:|---:|
| rating | 1 | 3 | 4 | 5 | 5 | 4.098 |
| user_ratings_count | 0 | 3 | 588 | 13600 | 22323 | 1483.724 |
| user_ratings_sum | 0 | 12 | 2266.3 | 53494.8 | 84364 | 5673.741 |
| vintage_ratings_count | 1 | 8 | 368 | 94117 | 263559 | 5642.137 |
| vintage_ratings_average | 0 | 0 | 4.1 | 4.4 | 4.7 | 3.918 |

## Sanity checks

- Unique reviewers: 36,782. Reviewers whose ratings_sum / ratings_count is outside [1, 5]: **0** of 36,768 (reviewers with count 0: 14).
- Leave-one-out mean (ratings_sum - rating) / (ratings_count - 1) outside [1, 5]: 0 of 72,214 rows; rows with ratings_count < 1: 14.
- Reviewers whose snapshot differs between their reviews: 438.
- Vintage rows with ratings_average = 0: 2679; with ratings_count <= 1: 102.

## Reviewer ratings_count buckets

| ratings_count | Reviewers | Reviews |
|---|---:|---:|
| 1 | 306 | 306 |
| 2-4 | 914 | 921 |
| 5-19 | 3,049 | 3,119 |
| 20-99 | 7,001 | 7,624 |
| 100+ | 25,498 | 60,550 |
| 0 or missing | 14 | 14 |

## Reviewer overlap across the wine-level split

- validation: 8,408 of 14,508 reviews are by a reviewer who also has a review in train.
- test: 8,451 of 14,505 reviews are by a reviewer who also has a review in train.
