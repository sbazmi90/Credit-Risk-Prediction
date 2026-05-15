"""
train.py
--------
Trains and evaluates credit-risk models on the UCI German Credit data.

This is the main entry point of the project. Running it end-to-end:

    python -m src.train

will produce:
    models/best_model.pkl       — the picked, refit, ready-to-predict pipeline
    reports/metrics.json        — machine-readable summary of all numbers
    reports/model_report.md     — human-readable evaluation write-up
    reports/figures/*.png       — five charts (ROC, KS, confusion, importance, cost)

Pipeline (what main() does in order):
  1. Load and clean the data           (src/data_loader.load_clean)
  2. Persist the clean data to SQLite  (src/data_loader.build_sqlite)
  3. Add derived features              (src/features.add_derived_features)
  4. Stratified train/test split (80/20) so default rate is preserved in both
  5. Build three model pipelines:
       - Logistic regression  (interpretable baseline; coefficients = signal direction)
       - Random forest        (non-linear, handles interactions, robust)
       - Gradient boosting    (often the strongest tabular model out of the box)
  6. 5-fold stratified cross-validation, scoring by ROC AUC
  7. Pick the best by mean CV AUC, refit on the full training set
  8. Evaluate every model on the held-out test set:
        ROC AUC, KS statistic, Gini coefficient
  9. Cost-sensitive threshold sweep:
        we assume cost(false negative) = 5 * cost(false positive)
        i.e. approving a defaulter costs the bank 5x what rejecting a good
        applicant does. (This 5:1 ratio is the cost matrix recommended in the
        original UCI codebook.)
        We pick the threshold that minimises total expected cost on the test set.
 10. Generate charts, save the trained pipeline, and write a Markdown report.
"""
# Lazy/string-style annotations so we can reference types we haven't imported eagerly.
from __future__ import annotations

# --- Standard library --------------------------------------------------------
import json                              # to write metrics.json
import logging                           # progress messages
import warnings                          # silence scikit-learn UserWarnings
from dataclasses import dataclass        # tidy struct for per-model results
from pathlib import Path                 # safer cross-platform paths
from typing import Dict, List            # nicer type hints

# --- Third-party -------------------------------------------------------------
import joblib                            # serialises sklearn pipelines (better than pickle for arrays)
import matplotlib.pyplot as plt          # plotting
import numpy as np                       # numeric arrays
import pandas as pd                      # tables
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,                                 # area under any (x, y) curve
    confusion_matrix,                    # 2x2 actual-vs-predicted counts
    precision_recall_curve,              # noqa: F401 (kept for future use)
    roc_auc_score,                       # convenience wrapper for ROC AUC
    roc_curve,                           # returns (fpr, tpr, thresholds)
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline    # chains preprocessing + classifier into one object

# --- Local modules -----------------------------------------------------------
from src import features as feat                      # our feature-engineering module
from src.data_loader import build_sqlite, load_clean  # our data-loading module

# Suppress harmless sklearn warnings (e.g. about deprecation of an arg we don't use).
warnings.filterwarnings("ignore", category=UserWarning)

# Configure logging once so every module-level log call is timestamped.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths and global config
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]   # project root (src/ -> ..)
FIG_DIR = PROJECT_ROOT / "reports" / "figures"       # PNG output directory
REPORT_PATH = PROJECT_ROOT / "reports" / "model_report.md"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
METRICS_PATH = PROJECT_ROOT / "reports" / "metrics.json"

RANDOM_STATE = 42       # seed for any randomness — guarantees reproducible runs
TEST_SIZE = 0.20        # hold out 20% of rows for final, untouched evaluation

# Cost matrix from the UCI codebook: a missed default (False Negative — we
# said "good" but the customer actually defaulted) is FIVE TIMES worse than
# wrongly rejecting a good applicant (False Positive). We use this to pick
# the production score threshold, not just maximise accuracy.
COST_FN = 5.0
COST_FP = 1.0


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
@dataclass
class ModelResult:
    """Tidy container for one model's metrics + the trained pipeline.

    Using a dataclass is a lightweight alternative to writing a class with a
    bunch of __init__/__repr__ boilerplate.
    """
    name: str               # human label, e.g. "logistic_regression"
    cv_auc_mean: float      # mean ROC AUC across 5 CV folds (training side only)
    cv_auc_std: float       # std of ROC AUC across folds — measure of stability
    test_auc: float         # final ROC AUC on the held-out test set
    test_ks: float          # Kolmogorov-Smirnov on test set
    test_gini: float        # Gini coefficient on test set (= 2*AUC - 1)
    pipeline: Pipeline      # the fitted sklearn Pipeline (preprocessor + classifier)


def ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic — max separation between TPR and FPR.

    KS is a credit-scoring staple: it answers "at the BEST possible
    threshold, what's the gap between the rate at which we catch defaulters
    and the rate at which we wrongly flag good customers?"
    Higher is better; KS > 0.30 is generally considered usable in industry.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def gini_coefficient(auc_score: float) -> float:
    """Gini coefficient. Trivially derived from AUC.

    Gini = 2 * AUC - 1. Industry convention: AUC 0.5 (random) <=> Gini 0,
    AUC 1.0 (perfect) <=> Gini 1. Banks tend to talk in Gini; data scientists
    tend to talk in AUC. They are the same number in different clothes.
    """
    return 2 * auc_score - 1


def expected_loss_curve(y_true, y_score, cost_fn=COST_FN, cost_fp=COST_FP):
    """Sweep candidate score thresholds and compute total cost at each.

    The bank approves an applicant when the model's predicted P(default) is
    BELOW some threshold `t`. We want to pick the `t` that minimises the
    total cost on the test set, where:
        total_cost = cost_fn * (# missed defaults) + cost_fp * (# rejected good loans)

    Returns a tidy DataFrame with columns:
        threshold              — the candidate threshold value
        cost                   — total weighted cost at this threshold
        approval_rate          — what fraction of applicants got approved
        default_rate_in_approved — % of approved who actually defaulted (book quality)
    """
    # 91 thresholds from 0.05 to 0.95 (0.01 steps). Excludes 0 and 1 because
    # those are degenerate ("approve everyone" / "reject everyone").
    thresholds = np.linspace(0.05, 0.95, 91)
    rows = []
    for t in thresholds:
        # Predicted default = 1 if probability >= threshold; else 0.
        y_pred = (y_score >= t).astype(int)

        # confusion_matrix returns [[tn, fp], [fn, tp]]; ravel() flattens to
        # (tn, fp, fn, tp). Class 1 = default.
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        # Decision logic:
        #   "Approve" = predicted GOOD (predicted class 0)  => tn + fn
        #   "Reject"  = predicted DEFAULT (predicted class 1) => tp + fp
        # Among approved, the actual defaulters are the false negatives (fn)
        # — those are the ones who slip through and cost us money.
        approved = tn + fn
        rejected = tp + fp
        total = approved + rejected

        # Apply the bank's asymmetric cost matrix.
        cost = cost_fn * fn + cost_fp * fp

        rows.append(
            {
                "threshold": t,
                "cost": cost,
                "approval_rate": approved / total,
                # Guard against div-by-zero in the unrealistic "approve nobody" case.
                "default_rate_in_approved": fn / approved if approved else 0.0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
def make_pipelines(df_train: pd.DataFrame) -> Dict[str, Pipeline]:
    """Build three sklearn Pipelines — one per candidate model.

    A Pipeline glues "preprocessor + classifier" into one object so:
      * cross-validation respects the train/validation split (no leakage),
      * we can `.fit()` once and `.predict_proba()` on raw DataFrames later,
      * the saved .pkl needs no companion code to make predictions.
    """
    # Build the shared preprocessor based on the training-set schema. We build
    # a FRESH preprocessor for each pipeline below so each pipeline owns its
    # own fitted state during CV (re-using one fitted transformer across folds
    # would leak validation-fold statistics into training).
    pre, _ = feat.build_preprocessor(df_train)

    return {
        # ---- Model 1: logistic regression -------------------------------------
        "logistic_regression": Pipeline(
            [
                ("pre", pre),                 # standard-scale + one-hot
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,        # default 100 isn't always enough; bump for stability
                        class_weight="balanced",  # up-weight the minority (default) class
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        # ---- Model 2: random forest -------------------------------------------
        "random_forest": Pipeline(
            [
                # Build a brand-new preprocessor so this pipeline doesn't share
                # fitted state with the logistic regression one.
                ("pre", feat.build_preprocessor(df_train)[0]),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,        # 400 trees — accuracy plateau on this dataset
                        max_depth=None,          # let trees grow until other limits stop them
                        min_samples_leaf=5,      # require at least 5 rows per leaf — gentle regulariser
                        class_weight="balanced", # same up-weighting as above
                        n_jobs=-1,               # use all CPU cores for tree fitting
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        # ---- Model 3: gradient boosting --------------------------------------
        "gradient_boosting": Pipeline(
            [
                ("pre", feat.build_preprocessor(df_train)[0]),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=300,    # 300 boosting rounds
                        learning_rate=0.05,  # smaller LR + more rounds = smoother fit
                        max_depth=3,         # shallow trees prevent overfitting
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def cross_validate_models(pipelines, X, y) -> List[ModelResult]:
    """Run 5-fold stratified CV on each pipeline and collect results.

    StratifiedKFold preserves the default rate in every fold — important when
    the positive class is only 30% of the data; plain KFold could give us
    folds with very different prevalences and noisy AUC estimates.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    for name, pipe in pipelines.items():
        # cross_val_score returns one AUC per fold (5 numbers). n_jobs=-1
        # parallelises folds across CPU cores.
        scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
        log.info(
            "%-22s  CV AUC = %.4f  (+/- %.4f)",
            name,
            scores.mean(),
            scores.std(),
        )
        results.append(
            ModelResult(
                name=name,
                cv_auc_mean=float(scores.mean()),
                cv_auc_std=float(scores.std()),
                # Test-side metrics get filled in later by evaluate_on_test.
                test_auc=float("nan"),
                test_ks=float("nan"),
                test_gini=float("nan"),
                pipeline=pipe,
            )
        )
    return results


def evaluate_on_test(result: ModelResult, X_test, y_test) -> ModelResult:
    """Compute test-set metrics on an ALREADY-FITTED pipeline."""
    # predict_proba returns (n_samples, 2). Column 1 = P(class==1) = P(default).
    y_score = result.pipeline.predict_proba(X_test)[:, 1]
    auc_ = roc_auc_score(y_test, y_score)
    result.test_auc = float(auc_)
    result.test_ks = float(ks_statistic(y_test, y_score))
    result.test_gini = float(gini_coefficient(auc_))
    return result


# ---------------------------------------------------------------------------
# Plots — each function saves one PNG. All plots use matplotlib, no seaborn,
# so the project has one fewer dependency.
# ---------------------------------------------------------------------------
def plot_roc(y_test, y_score, model_name: str, out: Path) -> None:
    """ROC curve: TPR vs FPR across all thresholds, plus diagonal reference."""
    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc_ = auc(fpr, tpr)                             # area under the curve
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"{model_name} (AUC = {auc_:.3f})", linewidth=2)
    # Dashed diagonal = a random classifier (AUC 0.5). Visual baseline.
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Default Prediction (Test Set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)                                   # free memory; important in long pipelines


def plot_ks(y_test, y_score, out: Path) -> None:
    """KS plot: TPR, FPR, and TPR-FPR (the 'KS' line) as functions of threshold.

    The KS statistic is the max gap between the TPR and FPR curves; we mark
    the threshold where that maximum occurs.
    """
    fpr, tpr, thr = roc_curve(y_test, y_score)
    ks = tpr - fpr                                   # vector of (tpr - fpr) at every threshold
    best_idx = int(np.argmax(ks))                    # index where the gap is widest
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(thr, tpr, label="TPR (sensitivity)", linewidth=2)
    ax.plot(thr, fpr, label="FPR", linewidth=2)
    ax.plot(thr, ks, label=f"KS (max = {ks[best_idx]:.3f})", linewidth=2, color="black")
    ax.axvline(thr[best_idx], linestyle="--", color="grey", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score threshold")
    ax.set_ylabel("Rate")
    ax.set_title("KS Statistic — Score Discrimination")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(y_test, y_pred, out: Path, title: str) -> None:
    """Plain 2x2 confusion-matrix heatmap with cell counts annotated."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred good", "Pred default"])
    ax.set_yticklabels(["Actual good", "Actual default"])
    # Write each count inside the cell. Use white text on dark cells, black on light.
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_feature_importance(pipeline: Pipeline, out: Path, top_n: int = 15) -> None:
    """Horizontal bar chart of the top N features by importance.

    Tree models expose `feature_importances_` (Gini-based importance).
    Linear models (logistic regression) only have `coef_`; we use absolute
    coefficient magnitude as a rough stand-in for importance.
    """
    pre = pipeline.named_steps["pre"]                # the preprocessor
    clf = pipeline.named_steps["clf"]                # the classifier
    names = pre.get_feature_names_out()              # post-encoding feature names

    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        ylabel = "Importance"
    elif hasattr(clf, "coef_"):
        # `coef_` is shape (1, n_features) for binary classifiers; ravel flattens it.
        importances = np.abs(clf.coef_).ravel()
        ylabel = "|coefficient|"
    else:
        # If the classifier exposes neither, just skip the plot silently.
        return

    # `argsort` returns indices that would sort ascending; reverse and take top_n.
    order = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(range(len(order))[::-1], importances[order])
    ax.set_yticks(range(len(order))[::-1])
    ax.set_yticklabels([names[i] for i in order], fontsize=8)
    ax.set_xlabel(ylabel)
    ax.set_title(f"Top {top_n} Features — Best Model")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_expected_loss(curve: pd.DataFrame, best_t: float, out: Path) -> None:
    """Two-axis chart: total cost (red, left) and approval rate (blue, right)
    against the score threshold. Dashed grey line marks the cost-minimising t.
    """
    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(curve["threshold"], curve["cost"], label="Total cost", color="tab:red", linewidth=2)
    ax1.set_xlabel("Approval threshold (predicted P(default))")
    ax1.set_ylabel("Total cost on test set", color="tab:red")
    ax1.axvline(best_t, linestyle="--", color="grey", linewidth=1,
                label=f"Optimal t = {best_t:.2f}")

    # `twinx` shares the x-axis but gets its own y-axis on the right side.
    ax2 = ax1.twinx()
    ax2.plot(curve["threshold"], curve["approval_rate"], label="Approval rate",
             color="tab:blue", linewidth=2)
    ax2.set_ylabel("Approval rate", color="tab:blue")

    ax1.set_title(f"Expected Loss vs Threshold (cost FN = {COST_FN}, cost FP = {COST_FP})")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def write_report(results: List[ModelResult], best: ModelResult,
                 best_threshold: float, best_cost: float,
                 approval_at_best: float, default_rate_in_approved: float) -> None:
    """Render a Markdown evaluation report. The README links to this file so
    a recruiter can read a one-page summary without running the code.
    """
    # Build the Markdown line-by-line into a list, then "\n".join() at the end.
    # That's easier to maintain than concatenating long f-strings.
    lines = [
        "# Credit Risk Model — Evaluation Report",
        "",
        "_Generated automatically by `src/train.py`._",
        "",
        "## Dataset",
        "- UCI Statlog (German Credit Data), 1,000 applicants, 30% default rate.",
        f"- Train/test split: {int((1-TEST_SIZE)*100)}% / {int(TEST_SIZE*100)}%, stratified, random_state={RANDOM_STATE}.",
        "",
        "## Cross-validated model comparison (5-fold, stratified)",
        "",
        "| Model | CV ROC AUC (mean) | CV ROC AUC (std) | Test ROC AUC | Test KS | Test Gini |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    # One markdown table row per model.
    for r in results:
        lines.append(
            f"| {r.name} | {r.cv_auc_mean:.4f} | {r.cv_auc_std:.4f} | "
            f"{r.test_auc:.4f} | {r.test_ks:.4f} | {r.test_gini:.4f} |"
        )

    lines += [
        "",
        f"**Best model:** `{best.name}` "
        f"(test ROC AUC = {best.test_auc:.4f}, KS = {best.test_ks:.4f}, "
        f"Gini = {best.test_gini:.4f}).",
        "",
        "## Threshold / expected-loss analysis",
        "",
        f"Using a banking cost matrix where missed defaults cost {COST_FN}x as much",
        f"as wrongly rejected good loans, the optimal score threshold on the test set is:",
        "",
        f"- **Optimal threshold (P(default)):** {best_threshold:.2f}",
        f"- **Total cost at optimum:** {best_cost:.0f}",
        f"- **Approval rate at optimum:** {approval_at_best:.1%}",
        f"- **Default rate among approved:** {default_rate_in_approved:.1%}",
        "",
        "## Figures",
        "",
        "- ![ROC](figures/roc_curve.png)",
        "- ![KS](figures/ks_curve.png)",
        "- ![Confusion matrix](figures/confusion_matrix.png)",
        "- ![Feature importance](figures/feature_importance.png)",
        "- ![Expected-loss curve](figures/expected_loss.png)",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines))
    log.info("Report written to %s", REPORT_PATH)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """End-to-end orchestration. Each step is logged so failures are easy to
    locate in the console output.
    """
    # Ensure output directories exist before anything tries to write to them.
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # --- 1. Load + clean data --------------------------------------------------
    log.info("Loading data...")
    df = load_clean()                # download (if needed) + decode + validate
    build_sqlite(df)                 # also persist to SQLite for ad-hoc analytics
    df = feat.add_derived_features(df)  # add the banking ratios/flags

    # Split features (X) from target (y). y must be int for sklearn classifiers.
    y = df["default"].astype(int)
    X = df.drop(columns=["default"])

    # --- 2. Train/test split ---------------------------------------------------
    # `stratify=y` ensures both halves keep the ~30% default prevalence, so the
    # test estimate isn't a fluke of an unlucky split.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # --- 3. Cross-validation across candidate models --------------------------
    log.info("Cross-validating models...")
    pipelines = make_pipelines(X_train)
    results = cross_validate_models(pipelines, X_train, y_train)

    # --- 4. Pick the winner by mean CV AUC and refit on the full train set ----
    best = max(results, key=lambda r: r.cv_auc_mean)
    log.info("Best by CV AUC: %s", best.name)
    best.pipeline.fit(X_train, y_train)

    # --- 5. Evaluate every model on the test set so the report is complete ----
    # We fit the non-best models too (CV doesn't leave us with fitted models),
    # purely so the comparison table has all the test-set numbers populated.
    for r in results:
        if r is best:
            evaluate_on_test(r, X_test, y_test)
        else:
            r.pipeline.fit(X_train, y_train)
            evaluate_on_test(r, X_test, y_test)

    # --- 6. Charts (always made from the BEST model) --------------------------
    y_score = best.pipeline.predict_proba(X_test)[:, 1]
    plot_roc(y_test, y_score, best.name, FIG_DIR / "roc_curve.png")
    plot_ks(y_test, y_score, FIG_DIR / "ks_curve.png")

    # --- 7. Threshold/cost analysis -------------------------------------------
    curve = expected_loss_curve(y_test, y_score)
    # `idxmin()` returns the index label of the row with the lowest cost.
    best_row = curve.loc[curve["cost"].idxmin()]
    best_t = float(best_row["threshold"])
    best_cost = float(best_row["cost"])
    plot_expected_loss(curve, best_t, FIG_DIR / "expected_loss.png")

    # Predictions at the cost-optimal threshold (used for the confusion matrix).
    y_pred_at_best = (y_score >= best_t).astype(int)
    plot_confusion(
        y_test,
        y_pred_at_best,
        FIG_DIR / "confusion_matrix.png",
        title=f"Confusion @ threshold = {best_t:.2f} ({best.name})",
    )
    plot_feature_importance(best.pipeline, FIG_DIR / "feature_importance.png")

    # --- 8. Persist everything -------------------------------------------------
    # joblib is sklearn's recommended serialiser; handles numpy arrays better
    # than the standard `pickle` module.
    joblib.dump(best.pipeline, MODEL_PATH)
    log.info("Saved model to %s", MODEL_PATH)

    # Machine-readable metrics snapshot — handy for diffing across model runs
    # or feeding into a CI report.
    metrics = {
        "best_model": best.name,
        "test_roc_auc": best.test_auc,
        "test_ks": best.test_ks,
        "test_gini": best.test_gini,
        "optimal_threshold": best_t,
        "optimal_cost": best_cost,
        "approval_rate_at_optimum": float(best_row["approval_rate"]),
        "default_rate_in_approved": float(best_row["default_rate_in_approved"]),
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        # Per-model breakdown so the JSON has everything the Markdown table has.
        "cv_results": {r.name: {
            "cv_auc_mean": r.cv_auc_mean,
            "cv_auc_std": r.cv_auc_std,
            "test_auc": r.test_auc,
            "test_ks": r.test_ks,
            "test_gini": r.test_gini,
        } for r in results},
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    # Render the human-readable Markdown report.
    write_report(
        results,
        best,
        best_threshold=best_t,
        best_cost=best_cost,
        approval_at_best=float(best_row["approval_rate"]),
        default_rate_in_approved=float(best_row["default_rate_in_approved"]),
    )

    # Final console summary so a CI run shows headline numbers without
    # opening the JSON file.
    print("\n=== Done ===")
    print(json.dumps({k: v for k, v in metrics.items() if k != "cv_results"}, indent=2))


# Standard Python idiom: run main() only if this file is invoked directly.
# That way `from src.train import expected_loss_curve` (e.g. from a notebook)
# imports the helpers without triggering a full training run.
if __name__ == "__main__":
    main()
