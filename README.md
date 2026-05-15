# Credit Risk Modeling — Loan Default Prediction

A compact, reproducible end-to-end project that predicts the probability a
bank loan applicant will default, evaluates the model with the metrics
banks actually use (ROC AUC, KS statistic, Gini), and chooses a
score threshold that minimises **expected cost** under a banking cost
matrix.

## The business question

> *Given an applicant's financial profile and loan characteristics,
> what is the probability they will default? Which factors drive default
> risk most, and where should the bank set its approval threshold to
> balance approval rate against expected loss?*

This is the classic credit-underwriting question — the single most
common ML use case across retail and commercial banks.

## Data

**UCI Statlog (German Credit Data)** — 1,000 applicants, 20 features,
binary target (good vs. bad credit).

- 30% of applicants in the dataset defaulted.
- Features cover credit history, account balances, employment,
  loan purpose, amount, duration, age, housing, and demographic
  attributes.
- Public, no auth required. The pipeline downloads it on first run from
  `https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data`
  and decodes the cryptic `A1x..A2x` codes into human-readable labels.

## How to reproduce

```bash
# from the repo root
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt

python -m src.train          # downloads data, trains, writes outputs
```

Total runtime is roughly 5–15 seconds on a laptop. After it finishes you
will have:

```
data/raw/german.data                  # raw download
data/processed/credit.db              # SQLite DB with cleaned table + 3 views
models/best_model.pkl                 # fitted sklearn Pipeline
reports/model_report.md               # human-readable evaluation
reports/metrics.json                  # machine-readable metrics
reports/figures/roc_curve.png
reports/figures/ks_curve.png
reports/figures/confusion_matrix.png
reports/figures/feature_importance.png
reports/figures/expected_loss.png
```

To explore interactively:

```bash
jupyter lab notebooks/
```

## Methodology

The pipeline lives in `src/` and is intentionally short:

1. **`data_loader.py`** — downloads the raw UCI file, attaches column
   names, decodes categorical codes, validates schema and the
   documented 30% default rate, and writes a SQLite DB
   (`data/processed/credit.db`) with three convenience views.
2. **`features.py`** — adds banking-style derived features
   (`amount_per_month`, `amount_to_age`, `is_long_term`,
   `is_high_installment`, `has_no_checking`) and exposes a sklearn
   `ColumnTransformer` that one-hot encodes categoricals and scales
   numerics.
3. **`train.py`** — trains three candidates with 5-fold stratified CV:
   - Logistic regression (interpretable baseline, class-weight balanced)
   - Random forest
   - Gradient boosting
   Picks the best by mean CV ROC AUC, refits on full training data,
   and reports test-set ROC AUC, **KS statistic**, **Gini**, and a
   confusion matrix at the cost-optimal threshold.

### Banking-specific evaluation

A high ROC AUC is necessary but not sufficient — what matters
operationally is *where you set the cutoff*. The training script
performs a **threshold sweep** under the cost matrix recommended in the
UCI codebook:

| Outcome | Cost |
|---|---|
| Approve a defaulter (false negative) | **5** |
| Reject a good applicant (false positive) | **1** |

`reports/figures/expected_loss.png` shows total cost vs. threshold and
the corresponding approval rate; `reports/model_report.md` records the
optimal threshold, total cost at that threshold, and the achieved
approval rate / default rate among approved.

## SQLite views

`data/processed/credit.db` includes three views any analyst can hit
without rerunning the pipeline:

- `v_default_rate_by_purpose`
- `v_default_rate_by_credit_history`
- `v_default_rate_by_age_band`

Example:

```bash
sqlite3 data/processed/credit.db "SELECT * FROM v_default_rate_by_purpose;"
```

## Folder structure

```
credit-risk-default-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/german.data           (created on first run)
│   └── processed/credit.db       (created on first run)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── features.py
│   └── train.py
├── reports/
│   ├── model_report.md           (created on first run)
│   ├── metrics.json              (created on first run)
│   └── figures/                  (created on first run)
└── models/
    └── best_model.pkl            (created on first run)
```

## Citation

Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine
Learning Repository.
