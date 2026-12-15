# Predicting wine ratings from Vivino reviews

Data Mining course project. We collected 105,610 Vivino reviews of 1,000 wines,
cleaned them to 72,534 English reviews of 994 wines, and predicted each review's
1–5 star rating from its text: as three bands (low < 3, medium 3 to < 4,
high ≥ 4) and as a number. We then measured how much the reviewer's usual
scoring and the wine's average add.

**Report:** [`report/report.pdf`](report/report.pdf) (13 pages). It describes
every step, the decisions behind it and all results; Appendix A lists every
experiment.

| Model (test split, 14,505 reviews) | R² | MAE | Macro F1 | Low-band F1 |
|---|---|---|---|---|
| Always the mean / majority band | 0.00 | 0.295 | 0.301 | 0.00 |
| Word + char TF-IDF (Ridge / LogReg) | 0.23 | 0.267 | 0.516 | 0.26 |
| Fine-tuned DistilRoBERTa, text only | 0.31 | 0.255 | 0.560 | 0.36 |
| DistilRoBERTa + reviewer + wine features | 0.46 | 0.221 | 0.596 | 0.36 |

## Data

The data is **not in this repository**. Download it separately:
[download link]

| File | Put it at | Needed for |
|---|---|---|
| `wines_with_reviews.jsonl` (raw reviews, 1,000 wines) | `data/` | everything |
| `review_context.csv` (numeric reviewer and wine statistics, no identifiers) | `data/context/` | context and transformer stacking experiments |

`data/cleaning_report.json` (counts only) is kept in the repository so the
cleaning can be checked. [`DATA_CARD.md`](DATA_CARD.md) describes how the data
was collected, cleaned and split.

The raw scraper output contains usernames and user IDs, so it is not
distributed. Reviews were collected once (October 2026) from Vivino's internal
review endpoint at one request every 1.5 s; Vivino's Terms of Service were not
confirmed, so please do not redistribute the data.

## Setup

Python 3.12 (developed on macOS, Apple M3) with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv312
uv pip install --python .venv312/bin/python -r requirements-lock.txt
```

The transformer needs its own environment (PyTorch, MPS):

```bash
uv venv --python 3.12 .venv-ft
uv pip install --python .venv-ft/bin/python -r requirements-finetune.txt
```

## Reproducing the results

Run from the repository root with `.venv312/bin/python` unless noted. Stage
names (S1–S8) match the report.

**1. Clean the data.** Rebuilds the official dataset byte for byte.

```bash
python clean_reviews.py                     # -> data/wines_with_reviews_cleaned.jsonl, data/cleaning_report.json
python converter.py --input data/wines_with_reviews_cleaned.jsonl   # -> data/wine_reviews_flat.jsonl
python audit_split.py                       # split checks and counts per band
python -m unittest -v test_evaluation       # tests for the shared metrics
```

**2. Text-only models (S1–S5).**

```bash
python train_models.py                      # S1 classifiers -> results/baseline
python train_models.py --task regression    # S1 regressors  -> results/regression
python run_experiments.py                   # S2 grouped-CV study -> results/experiments
python prepare_semantic_model.py            # downloads the MiniLM encoder (S3, S4, S5)
python run_experiments.py --semantic-only --embedding-model-dir artifacts/minilm --output-dir results/semantic
python run_experiments.py --robust-only --embedding-model-dir artifacts/minilm --output-dir results/robust
python analyze_experiments.py               # compares S2-S4 -> results/comparison
python run_evaluation.py fit --seeds 42 7 123 2024 9001   # S5 unified evaluation
python run_evaluation.py report             # -> results/evaluation/summary.md
```

**3. Reviewer and wine context (S6).** Needs `data/context/review_context.csv`.
`join_context.py` builds that file from the raw scraper output, which is not
distributed.

```bash
python run_context_experiments.py step3     # models A-G and the boosted stack
python run_context_experiments.py step4     # deviation-target model
python run_context_experiments.py report    # -> results/summary.md
```

**4. Fine-tuned transformer (S7).** About 4 hours on an M3 MacBook; uses `.venv-ft`.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-ft/bin/python finetune_transformer.py tune
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-ft/bin/python finetune_transformer.py folds
.venv-ft/bin/python run_finetune_experiments.py   # stacking -> results/finetune_summary.md
```

**5. Report figures and tables (S8).**

```bash
python report/make_figures.py               # figures, Appendix A table, cut-point analysis
```

The final `report/report.pdf` was written separately (LaTeX); its source is not part of this repository.

## Collecting the data (for reference)

The scraper is a Bun + Playwright script. It is kept so the collection method
can be checked; rerunning it is not needed to reproduce the results.

```bash
bun install
bun run discover    # discover-ids.js: wine IDs from one Explore result -> wine-ids.txt
bun run smoke       # scraper.js on 3 wines
bun run scrape      # scraper.js: up to 120 reviews per wine, checkpointed to data/vivino_reviews.ndjson
```

## Repository layout

| Path | Contents |
|---|---|
| `report/` | final report (`report.pdf`), figures, tables and the figure script |
| `clean_reviews.py`, `converter.py` | cleaning and flattening |
| `wine_training.py`, `wine_regression.py`, `wine_experiments.py` | model definitions and the shared split |
| `evaluation.py`, `run_evaluation.py` | shared metrics, wine-level bootstrap, multi-seed evaluation |
| `join_context.py`, `run_context_experiments.py`, `src/context_features.py` | reviewer and wine context features |
| `finetune_transformer.py`, `run_finetune_experiments.py` | transformer fine-tuning and stacking |
| `predict_reviews.py` | predicts bands or ratings for new review text with a saved model |
| `results/` | metrics and summaries of every stage (large prediction files are not committed) |
| `scraper.js`, `discover-ids.js`, `wine-ids.txt` | data collection |
