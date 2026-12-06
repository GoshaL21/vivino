# Reviewer and wine context features: summary

**Question.** Text-only models plateau at R² ≈ 0.20–0.23. Is that because a star rating mixes what the review says with how the reviewer usually scores?
**Answer: largely yes.** On the test set (14,505 reviews, 198 wines, scored once), adding the reviewer's leave-one-out usual score raises R² from **0.230 to 0.331** (+0.101, 95% CI [+0.090, +0.113]). Adding the wine's average raises it a further +0.030.

| | R² [95% CI] | MAE [95% CI] | Macro F1 (classifier) [95% CI] |
|---|---|---|---|
| A dummy | −0.002 | 0.295 | 0.301 |
| B text only | 0.230 [0.211, 0.244] | 0.267 [0.258, 0.276] | 0.516 [0.493, 0.537] |
| C reviewer only | 0.139 | 0.276 | 0.371 |
| D wine only | 0.081 | 0.274 | 0.319 |
| E text + reviewer | 0.331 [0.310, 0.349] | 0.250 [0.243, 0.258] | 0.543 [0.518, 0.564] |
| F text + wine | 0.274 [0.254, 0.291] | 0.255 [0.246, 0.265] | 0.495 [0.471, 0.517] |
| G text + reviewer + wine | 0.361 [0.340, 0.379] | 0.241 [0.233, 0.250] | 0.544 [0.517, 0.566] |
| G, HGB stack | 0.388 [0.365, 0.408] | 0.232 [0.223, 0.241] | 0.550 [0.530, 0.569] |
| H deviation target (step 4) | 0.277 [0.251, 0.301] | 0.264 [0.256, 0.271] | 0.434 (regression cut at 3/4) |

All metrics, CIs, per-band MAE and confusion matrices are in `context_features_results.csv`. Paired differences are in `context/paired_differences.csv`.

## What changed
- **The rating is predicted better.** E − B: MAE −0.017 [−0.019, −0.015], R² +0.101, Spearman 0.45 → 0.55. G − B: R² +0.131 [+0.117, +0.145]. G − E: +0.030 [+0.021, +0.039], so the wine adds a small amount on top of the reviewer.
- **The medium band improves most.** Medium-band MAE falls from 0.396 (B) to 0.349 (E). Medium F1 rises from 0.40 to 0.45–0.48.
- **Macro F1 rises modestly but beyond noise.** E − B +0.027 [+0.008, +0.045]; G − B +0.028 [+0.010, +0.045].
- **Reviewers with little history gain the most per review.** See `context_features_diagnostics.png`: R² gain +0.30 for ≤ 1 rating (n = 65) vs +0.09 for 100+ ratings (n = 12,083). For reviewers with no history, `user_mean` falls back to mu, so that gain comes from `is_new_reviewer`. New reviewers rate higher on average (4.40 vs 4.07), so it is not a history effect. The small buckets have wide CIs.

## What did not change
- **The low class stays hard.** Low F1 is 0.26 (B) vs 0.27 (E, G, HGB), and low-band MAE stays around 1.4–1.6. A reviewer's usual score says little about the rare bad bottle.
- **The wine alone does not help classification.** F − B macro F1 is −0.020 [−0.042, +0.002].
- **Step 4 is worse than E.** Predicting `y − user_mean` from text and adding `user_mean` back gives R² 0.277 vs 0.331 (−0.054 [−0.064, −0.045]). Cut at 3/4, its macro F1 is 0.434 vs E's 0.455 under the same cut. A likely reason: fixing the weight on `user_mean` at 1 over-trusts it, while E learns that weight from data. (Not tested separately.)

## Leakage checks (done before reporting)
- **The leave-one-out step is necessary.** Using the reviewer mean *with* the review still inside correlates 0.68 with the rating for reviewers with ≤ 4 ratings, against 0.18 after leave-one-out (`context/leakage_check.json`).
- **The as-specified HGB stack leaked.** On the wine LOO features alone, HGB reached validation R² **0.816**, against 0.072 for Ridge. Within a vintage, the LOO value differs between reviews only by −rating/(count−1), and trees decode it. Permuting the values within each vintage dropped HGB to −0.43 and left Ridge unchanged (`context/leakage_permutation_check.csv`).
- **What I changed for HGB.** The stack uses the vintage-constant displayed average instead of the LOO average. Vivino hides averages below 25 ratings, so a single review's weight in it is at most 4%.
- **The linear rows A–G use LOO exactly as specified.** They pass the same within-vintage and within-reviewer permutation check.

## Caveats
- **User statistics are a snapshot from scrape time** (October 2026), not the reviewer's history at review time. 438 reviewers have different snapshots across their reviews. Leave-one-out removes only the review itself, not later ratings.
- **The wine average is available at prediction time but includes other reviews of the same wine**, including other test reviews. The wine group is metadata, not a text signal.
- **The low-rating class is small:** 136 test reviews (409 train, 137 validation). Low-band metrics have wide CIs.
- **Reviewers cross the split.** 58% of test reviews are by a reviewer who also has a train review. The features use only that reviewer's Vivino totals, not train labels, but the split is wine-level, not reviewer-level.
- **Some chosen parameters sit at the edge of their grids.** Examples are C = 3 for B and F, alpha = 30 for C, and the smallest HGB learning rate. I did not widen the grids after seeing test results.
- **The review id is recovered, not given.** The official file has no review id, so it was recovered by in-order matching of text and rating within each wine: 72,534 of 72,534 matched, 0 duplicates (`context/join_report.md`).
