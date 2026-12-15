# Evaluation summary

Test split of seed 42; 95% CIs from 2000 wine-level bootstrap samples. 'vs baseline' is the paired difference with its CI; 'within noise' means the CI contains 0. Across-seed columns: mean ± SD of the test value over split seeds [7, 42, 123, 2024, 9001].

## Band classification (low < 3, medium 3 to < 4, high >= 4)

| Model | Macro F1 [95% CI] | Low P / R / F1 | Medium F1 | High F1 | QWK | Low PR-AUC [95% CI] | Macro F1 vs baseline | Macro F1 across seeds |
|---|---|---|---|---|---|---|---|---|
| majority | 0.301 [0.298, 0.304] | 0.00 / 0.00 / 0.00 | 0.000 | 0.904 | 0.000 | 0.009 [0.007, 0.012] | -0.196 [-0.219, -0.174] worse | 0.301 ± 0.000 |
| logreg_tfidf_stats | 0.498 [0.477, 0.519] | 0.18 / 0.31 / 0.23 | 0.428 | 0.834 | 0.338 | 0.179 [0.125, 0.255] | baseline | 0.488 ± 0.006 |
| logreg_word_char_soft | 0.532 [0.508, 0.557] | 0.32 / 0.26 / 0.29 | 0.413 | 0.893 | 0.372 | 0.197 [0.138, 0.278] | +0.035 [+0.019, +0.052] better | 0.513 ± 0.013 |
| linear_svc_word_char | 0.495 [0.471, 0.517] | 0.30 / 0.18 / 0.22 | 0.407 | 0.854 | 0.319 | 0.130 [0.089, 0.195] | -0.003 [-0.026, +0.018] within noise | 0.480 ± 0.011 |
| complement_nb | 0.437 [0.421, 0.454] | 0.06 / 0.04 / 0.04 | 0.420 | 0.846 | 0.303 | 0.087 [0.057, 0.133] | -0.061 [-0.086, -0.037] worse | 0.428 ± 0.007 |
| nb_svm | 0.459 [0.438, 0.482] | 0.23 / 0.07 / 0.11 | 0.415 | 0.852 | 0.319 | 0.137 [0.093, 0.201] | -0.038 [-0.064, -0.014] worse | 0.455 ± 0.006 |
| logreg_minilm | 0.481 [0.459, 0.503] | 0.19 / 0.31 / 0.24 | 0.318 | 0.888 | 0.297 | 0.168 [0.114, 0.240] | -0.016 [-0.041, +0.005] within noise | 0.471 ± 0.018 |

## Rating regression (1-5)

| Model | MAE [95% CI] | Low MAE [95% CI] | Medium MAE | High MAE | R² | Spearman | Band macro F1 (cut at 3, 4) | Low PR-AUC | MAE vs baseline | Low MAE vs baseline | MAE across seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| median | 0.291 [0.276, 0.306] | 1.890 [1.771, 2.006] | 0.429 | 0.245 | -0.069 | 0.000 | 0.301 | 0.009 | +0.025 [+0.017, +0.033] worse | +0.170 [+0.140, +0.202] worse | 0.284 ± 0.006 |
| ridge_tfidf | 0.266 [0.256, 0.276] | 1.720 [1.605, 1.833] | 0.413 | 0.220 | 0.211 | 0.449 | 0.432 | 0.102 | baseline | baseline | 0.264 ± 0.003 |
| ridge_word_char | 0.264 [0.255, 0.275] | 1.710 [1.595, 1.821] | 0.408 | 0.219 | 0.219 | 0.459 | 0.434 | 0.108 | -0.001 [-0.002, -0.001] better | -0.010 [-0.014, -0.006] better | 0.263 ± 0.003 |
| ridge_word_char_weighted | 0.395 [0.384, 0.405] | 1.054 [0.937, 1.167] | 0.312 | 0.404 | -0.437 | 0.309 | 0.363 | 0.179 | +0.130 [+0.121, +0.137] worse | -0.665 [-0.729, -0.608] better | 0.396 ± 0.004 |
| ridge_minilm | 0.279 [0.269, 0.289] | 1.738 [1.628, 1.843] | 0.433 | 0.231 | 0.155 | 0.361 | 0.407 | 0.092 | +0.013 [+0.011, +0.015] worse | +0.019 [-0.010, +0.049] within noise | 0.276 ± 0.004 |
| ridge_minilm_weighted | 0.535 [0.524, 0.548] | 0.856 [0.754, 0.960] | 0.378 | 0.563 | -1.443 | 0.218 | 0.271 | 0.143 | +0.270 [+0.259, +0.280] worse | -0.864 [-0.948, -0.777] better | 0.530 ± 0.006 |
| svr_word_char | 0.264 [0.255, 0.275] | 1.763 [1.649, 1.876] | 0.416 | 0.217 | 0.198 | 0.452 | 0.427 | 0.101 | -0.001 [-0.002, -0.000] better | +0.043 [+0.029, +0.058] worse | 0.262 ± 0.003 |

## Confusion matrices (test, seed 42; rows = true low/medium/high, columns = predicted)

- majority: [[0, 0, 136], [0, 0, 2397], [0, 0, 11972]]
- logreg_tfidf_stats: [[42, 79, 15], [93, 1402, 902], [93, 2668, 9211]]
- logreg_word_char_soft: [[36, 63, 37], [46, 932, 1419], [29, 1121, 10822]]
- linear_svc_word_char: [[24, 78, 34], [37, 1178, 1182], [18, 2133, 9821]]
- complement_nb: [[5, 108, 23], [20, 1278, 1099], [63, 2309, 9600]]
- nb_svm: [[10, 99, 27], [23, 1232, 1142], [11, 2212, 9749]]
- logreg_minilm: [[42, 40, 54], [95, 644, 1658], [79, 975, 10918]]

## Models

- **majority**: always predicts high
- **logreg_tfidf_stats**: baseline: LogReg, word TF-IDF + text statistics, balanced weights
- **logreg_word_char_soft**: LogReg, word+char TF-IDF, softer class weights (earlier best)
- **linear_svc_word_char**: linear SVM, word+char TF-IDF, balanced weights
- **complement_nb**: Complement Naive Bayes, word TF-IDF
- **nb_svm**: NB-SVM (Wang & Manning), one-vs-rest
- **logreg_minilm**: LogReg on frozen MiniLM embeddings, softer class weights
- **median**: always predicts the training median
- **ridge_tfidf**: baseline: Ridge, word TF-IDF
- **ridge_word_char**: Ridge, word+char TF-IDF, no weighting
- **ridge_word_char_weighted**: Ridge, word+char TF-IDF, band-balanced weights (weighting only)
- **ridge_minilm**: Ridge, MiniLM embeddings, no weighting (embeddings only)
- **ridge_minilm_weighted**: Ridge, MiniLM embeddings, band-balanced weights (both; the earlier MiniLM row)
- **svr_word_char**: linear SVR, word+char TF-IDF (earlier best MAE)
