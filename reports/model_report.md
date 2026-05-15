# Credit Risk Model — Evaluation Report

_Generated automatically by `src/train.py`._

## Dataset
- UCI Statlog (German Credit Data), 1,000 applicants, 30% default rate.
- Train/test split: 80% / 20%, stratified, random_state=42.

## Cross-validated model comparison (5-fold, stratified)

| Model | CV ROC AUC (mean) | CV ROC AUC (std) | Test ROC AUC | Test KS | Test Gini |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 0.7639 | 0.0522 | 0.8089 | 0.5548 | 0.6179 |
| random_forest | 0.7968 | 0.0447 | 0.8026 | 0.4976 | 0.6052 |
| gradient_boosting | 0.7756 | 0.0418 | 0.8029 | 0.4905 | 0.6057 |

**Best model:** `random_forest` (test ROC AUC = 0.8026, KS = 0.4976, Gini = 0.6052).

## Threshold / expected-loss analysis

Using a banking cost matrix where missed defaults cost 5.0x as much
as wrongly rejected good loans, the optimal score threshold on the test set is:

- **Optimal threshold (P(default)):** 0.30
- **Total cost at optimum:** 91
- **Approval rate at optimum:** 36.5%
- **Default rate among approved:** 5.5%

## Figures

- ![ROC](figures/roc_curve.png)
- ![KS](figures/ks_curve.png)
- ![Confusion matrix](figures/confusion_matrix.png)
- ![Feature importance](figures/feature_importance.png)
- ![Expected-loss curve](figures/expected_loss.png)
