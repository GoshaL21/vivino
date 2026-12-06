# Fine-tuned transformer and stacking: summary

**Question.** Does a fine-tuned transformer read the review text better than TF-IDF (test R² 0.230, low-class F1 ≈ 0.26)?
**Answer: yes, on both counts.** distilroberta-base, text only (H), reaches test R² **0.312**, a gain of +0.082 [+0.066, +0.098] over B. Low-class F1 rises to **0.34–0.36**. Stacked with reviewer and wine features (J), test R² is **0.456**.

Test set: 14,505 reviews, 198 wines, scored once. CIs come from 1,000 wine-bootstrap resamples, with the same draws as the earlier rows, so differences are paired.

| | R² [95% CI] | MAE | R² vs B | R² vs E | Macro F1 (classifier) | Low F1, cut / classifier |
|---|---|---|---|---|---|---|
| B TF-IDF | 0.230 [0.211, 0.244] | 0.267 | — | −0.101 | 0.516 | 0.01 / 0.26 |
| E TF-IDF + reviewer | 0.331 [0.310, 0.349] | 0.250 | +0.101 | — | 0.543 | 0.04 / 0.27 |
| G-HGB (earlier) | 0.388 [0.365, 0.408] | 0.232 | +0.158 | +0.057 | 0.550 | 0.16 / 0.27 |
| H transformer | 0.312 [0.287, 0.334] | 0.255 | +0.082 [+0.066, +0.098] | −0.019 [−0.038, +0.001] | 0.560 | 0.34 / 0.36 |
| I H + reviewer | 0.409 [0.386, 0.428] | 0.236 | +0.179 | +0.078 [+0.063, +0.092] | 0.598 | 0.38 / 0.39 |
| J I + wine | **0.456** [0.433, 0.474] | **0.221** | +0.226 [+0.209, +0.241] | +0.125 [+0.108, +0.140] | 0.596 | 0.36 / 0.36 |
| K J + TF-IDF | 0.455 [0.431, 0.472] | 0.221 | +0.225 | +0.124 | 0.600 | 0.36 / 0.37 |

"Cut" bands come from the predicted rating (cut at 3 and 4). "Classifier" bands come from an HGB classifier (LogReg for B and E) with square-root inverse-frequency class weights. Everything is in `finetune_results.csv`.

## What improved
- **Text understanding.** H beats B on MAE (−0.012 [−0.014, −0.010]), R² and Spearman (0.45 → 0.51). With no reviewer information, H matches E on R² (−0.019, CI includes 0).
- **The low class, the main gain.** All figures are on test, using the predicted rating as the score; there are 136 low reviews in test, 137 in validation and 409 in train.

  | | Low P | Low R | Low F1 [95% CI] | PR-AUC [95% CI] |
  |---|---|---|---|---|
  | B | 0.50 | 0.01 | 0.01 [0.00, 0.05] | 0.149 [0.095, 0.213] |
  | E | 0.50 | 0.02 | 0.04 [0.00, 0.09] | 0.179 [0.114, 0.249] |
  | H | 0.40 | 0.29 | 0.34 [0.26, 0.40] | 0.293 [0.216, 0.373] |
  | J | 0.46 | 0.30 | 0.36 [0.28, 0.44] | 0.333 [0.253, 0.411] |

  The Ridge models almost never predict below 3. Their low-class F1 of about 0.26 came only from the separately trained classifier.
- **Stacking.** Context features add more on top of the transformer than on top of TF-IDF. J − E is +0.125 R². Classifier macro F1 rises from 0.516 (B) and 0.543 (E) to about 0.60 (I/J/K): +0.053 [+0.027, +0.076] over E.

## What did not improve
- **TF-IDF adds nothing once the transformer is in.** K equals J (R² 0.455 vs 0.456).
- **The low class is still hard.** Recall is about 0.3, and low-band MAE is still 1.2 (B: 1.6).
- **High-band accuracy is unchanged.** High-class F1 is about 0.91 for every model.

## Error analysis (H, test; `finetune/error_analysis.md`)
29 of the 30 largest errors are low ratings that H over-predicts. The failures fall into a few groups:
1. **Neutral tasting notes rated 1–2.5.** For example, "chocolate oak vanilla plum leather…" rated 1.0. The text carries no verdict, so the model predicts a typical 4.
2. **Off-topic or anecdotal text** with no wine judgement.
3. **Hedged negatives.** For example, "way too sweet for me, others loved it" or "not sure my review is fair". The model gets the direction right but predicts 3.1–3.7.
4. **Positive or mismatched wording with a low rating.** For example, "Quite refreshing!" or "very good wine! big fan" rated 1–2.5. These look like rating-scale slips or sarcasm.
5. **Suspected faulty bottles** ("something may have been wrong with this bottle").

The 20 worst-missed low reviews come from somewhat harsher reviewers: usual score 3.73 against a test mean of 3.88. Their text is barely shorter than average (22.6 vs 25.2 words), so short text is not the main cause.

## Checks
- **Folds.** No wine is shared between any fold's training part and its held-out part. The held-out parts cover train + validation exactly once. TF-IDF used the same folds.
- **Shuffle check.** Shuffling the transformer prediction within each wine, on validation, drops stacked R² from 0.371 → −0.115 (I), 0.420 → −0.029 (J) and 0.426 → 0.132 (K). The stackers rely on per-review text, as they should.
- **No R² is above 0.6.**

## Caveats
- **Single seed, single run.** The CIs cover test sampling only, not training variance. MPS kernels are not bit-for-bit deterministic.
- **Learning rate and epochs were chosen among near-ties.** The top 3 settings were within 0.002 validation MAE, so the user chose among them by validation low-class F1. The chosen setting is 2e-5 for 2 epochs (the automatic MAE choice was 3e-5 for 2 epochs).
- **The validation scores were mid-schedule.** They came from a run whose learning-rate decay was planned over 3 epochs. The fold models decayed over 2 epochs.
- **Test predictions are a 5-model average, while stacker training used single-model out-of-fold predictions.** The averaging likely helps H on test (validation R² 0.279 vs test 0.312) and slightly shifts the stacker's input distribution.
- **Compute budget.** This was an M3 MacBook on MPS, with throttling: epochs slowed from 7 to 13 minutes. Tuning took 108 min, the folds 112 min and stacking about 5 min. There was a 3-point learning-rate grid, at most 3 epochs, and no DeBERTa.
- **Carried over from the context task.** User statistics are a scrape-time snapshot. The displayed wine average includes other reviews of the same wine. The low class is small.

## Commands to rerun
```
uv venv --python 3.12 .venv-ft && uv pip install --python .venv-ft/bin/python -r requirements-finetune.txt
python join_context.py --raw /path/to/raw_data.ndjson                 # numeric context (not committed)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-ft/bin/python benchmark_transformer.py
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i .venv-ft/bin/python finetune_transformer.py tune  > results/finetune/tune.log 2>&1
PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i .venv-ft/bin/python finetune_transformer.py folds > results/finetune/folds.log 2>&1
.venv-ft/bin/python run_finetune_experiments.py > results/finetune/step4.log 2>&1   # needs results/context/predictions/step3.npz
```
`folds` reads `results/finetune/tuning/fold_setting.json` (2e-5, 2 epochs) and skips finished folds on restart.
