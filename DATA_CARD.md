# Data card: Vivino English review ratings

Official dataset for all experiments: `data/wine_reviews_flat.jsonl`
(SHA-256 `3127d1d5…6802`). One row per review.

## Source and collection

- Vivino, via the site's internal, undocumented endpoint `/api/wines/<id>/reviews`,
  called from inside a visible Chromium page driven by Playwright (`scraper.js`).
  50 reviews per request, `language=en` requested, 1.5 s between requests.
- Wine list: 1,000 IDs from one Vivino Explore result (`discover-ids.js`,
  `wine-ids.txt`). The choice of that search shapes everything downstream.
- Up to 120 reviews per wine, in the order the endpoint returned them. This is
  not a random sample of each wine's reviews. One snapshot in time (October 2026).
- The `language=en` request parameter did not filter reliably: 14.1% of the raw
  reviews were detected as another language, and a further 3.9% as uncertain
  (see below).

## From raw to official (counts from `data/cleaning_report.json`)

Raw: `data/wines_with_reviews.jsonl`, 1,000 wines, 105,610 reviews.
Filters run in this order inside `clean_reviews.py`; each review is counted
once, at the first filter that removes it.

| Step | Removed | Rule |
|---|---:|---|
| Emoji | 7,105 | Whole review dropped if it contains any Unicode emoji |
| Empty / no letters | 494 | Missing text, or no alphabetic character after normalization |
| Corrupt text | 0 | Unicode replacement characters or unpaired surrogates |
| Non-English | 14,925 | Lingua (all languages, min. relative distance 0.05) says another language |
| Uncertain language | 4,115 | Lingua cannot decide |
| Too short | 6,432 | Fewer than 5 words (words must contain a letter or digit) |
| Duplicate | 5 | Identical normalized text and rating within the same wine |
| **Kept** | **72,534** | 994 wines (6 wines lost all their reviews) |

Before filtering, the text is normalized: HTML entities and markup are decoded or
stripped, URLs removed, invisible characters removed, whitespace collapsed,
Unicode NFC. Case, punctuation and numbers are kept. `converter.py` then
flattens the cleaned file to one row per review.

Reproduced on 2026-11-25 with Python 3.12.16: rerunning `clean_reviews.py` and
`converter.py` on the raw file gives byte-identical output and report.

Fields: `wine_id`, `wine_name`, `rating` (wine-level Vivino average, missing for
530 of 994 wines; **not** used as a feature), `review_index`, `review_rating`
(target), `review_text`. No user identifiers of any kind.

Effect of the emoji filter on ratings: dropped emoji reviews have mean 4.118
and 0.35% low, vs 4.098 and 0.94% low in the kept data. The kept rating
distribution is close to the raw one (raw: mean 4.108, 1.00% low).

## Target and bands

`review_rating`, 1.0–5.0 in steps of 0.1 (strongly concentrated at 4.0 and 4.5).
Fixed bands: low `< 3`, medium `3 to < 4`, high `>= 4`.

## Split

`wine_training.split_reviews(seed=42)`: `StratifiedGroupKFold(n_splits=5)` over
review bands; fold 0 = test, fold 1 = validation, folds 2–4 = train (about 60/20/20).
Groups are wines, and wines that share an identical normalized review text are
joined into one group (40 groups join 110 wines; the largest joins 22). No wine
appears in two splits (checked by `audit_split.py`).

| Split | Reviews | Wines | Low | Medium | High | Wines with ≥1 low review |
|---|---:|---:|---:|---:|---:|---:|
| Train | 43,521 | 599 | 409 (0.94%) | 7,190 | 35,922 | 240 |
| Validation | 14,508 | 197 | 137 (0.94%) | 2,396 | 11,975 | 81 |
| Test | 14,505 | 198 | 136 (0.94%) | 2,397 | 11,972 | 87 |

No wine has a mean review rating below 3, so low ratings are individual
reviews spread over many wines, not a set of "bad wines".

## Known limitations

- Wine selection comes from one Explore query, so it is not representative of Vivino.
- Reviews are the first ≤120 the endpoint returned per wine, not a random sample.
- Emoji reviews and short reviews are excluded, so results do not cover them.
- Language detection is heuristic; very short or mixed-language reviews may be misclassified.
- Only 682 low reviews in total, and 136 in test, so low-band metrics have wide uncertainty.
