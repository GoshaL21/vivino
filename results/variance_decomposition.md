# How much of a rating do the words, the person and the wine explain?

Test split (14,505 reviews, 198 wines), Ridge regression, R² on the 1-5 rating. Gains are paired differences over text only with 95% CIs from 1,000 wine-bootstrap resamples.

| Source | Model | R² | R² gained over text only [95% CI] |
|---|---|---:|---:|
| words | B: text only | 0.230 | (reference) |
| person alone | C: reviewer features only | 0.139 | — |
| wine alone | D: wine features only | 0.081 | — |
| words + person | E: text + reviewer | 0.331 | +0.101 [+0.090, +0.113] |
| words + wine | F: text + wine | 0.274 | +0.043 [+0.032, +0.054] |
| words + person + wine | G: text + reviewer + wine | 0.361 | +0.131 [+0.117, +0.145] |
| same, boosted stack | G_hgb | 0.388 | +0.158 [+0.143, +0.173] |

## In plain words

- **The words** of a review explain about 23% of the variation in star ratings.
- **The person** explains about 14% on their own, and adds about 10 percentage points on top of the words: how a reviewer usually scores is the largest piece of information missing from the text.
- **The wine** explains about 8% on its own and adds about 4 percentage points on top of the words.
- **Words + person + wine** explain about 36% with a linear model (39% with the boosted stack). The two context gains overlap only slightly (+0.101 + +0.043 vs +0.131 together).
- About 61% of the variation is explained by none of them (rating noise, 0.1-step rounding, mood, things the review does not say).

This is an incremental decomposition, not an exact variance partition: each gain is measured on top of text only, with the same Ridge model and test split. The wine features are flagged as metadata: the vintage average is known at prediction time but includes other reviews of the same wine.
