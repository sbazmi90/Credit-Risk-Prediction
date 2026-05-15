"""
features.py
-----------
Feature engineering for the German Credit data.

This module is the bridge between the cleaned DataFrame produced by
`data_loader.py` and the machine-learning pipeline in `train.py`. It does
two things:

  1. Adds a handful of "derived" features — ratios and flags that a credit
     analyst would compute by hand. These often help models a lot because
     they encode domain knowledge (e.g. "monthly burden" is more meaningful
     than "loan amount" or "duration" in isolation).

  2. Builds a sklearn `ColumnTransformer` that:
        - one-hot encodes categorical columns (with handle_unknown="ignore",
          so unseen categories at prediction time don't crash anything),
        - standard-scales numeric columns (mean 0, std 1, which logistic
          regression and many other models expect).

Public API:
    add_derived_features(df) -> DataFrame with extra ratio features
    build_preprocessor(df)   -> (ColumnTransformer, feature_columns)
    get_feature_names(pre)   -> list of names AFTER fitting (post one-hot)

Derived features (banking-style):
  - amount_per_month       = credit_amount / duration_months
        => approximate monthly cash outflow
  - amount_to_age          = credit_amount / age_years
        => leverage relative to life stage
  - is_long_term           = duration_months >= 24
        => long loans are riskier
  - is_high_installment    = installment_rate_pct >= 4
        => high payment burden flag
  - has_no_checking        = checking_account_status == "no checking account"
        => historically a strong default signal
"""
# Lazy/string-based type hints — lets us reference types without importing them eagerly.
from __future__ import annotations

# `List` and `Tuple` for richer return-type hints.
from typing import List, Tuple

import numpy as np                                      # noqa: F401  (kept for future numeric ops)
import pandas as pd                                     # DataFrame library
from sklearn.compose import ColumnTransformer           # applies different transforms per column
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # the two transforms we use


# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
# Numeric columns that already exist in the cleaned DataFrame. We'll standard-
# scale these (subtract the mean, divide by the std).
NUMERIC_BASE = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since",
    "age_years",
    "existing_credits_at_bank",
    "dependents",
]

# Numeric columns we CREATE in `add_derived_features`. Same scaling treatment.
DERIVED_NUMERIC = [
    "amount_per_month",
    "amount_to_age",
]

# Boolean (0/1) flags we create. Treating them as numeric is fine because they
# already live in [0, 1] — scaling them just centers them, no harm done.
DERIVED_BOOL = [
    "is_long_term",
    "is_high_installment",
    "has_no_checking",
]

# Categorical columns — these get one-hot encoded (each unique value becomes
# its own 0/1 column). One-hot avoids implying any ordering between categories.
CATEGORICAL = [
    "checking_account_status",
    "credit_history",
    "purpose",
    "savings_account",
    "employment_since",
    "personal_status_sex",
    "other_debtors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a *copy* with banking-style derived features added.

    We always copy first so we never mutate the caller's DataFrame — that
    would be a nasty source of bugs if the caller reused the original.
    """
    out = df.copy()

    # Average monthly principal: how much of the loan must be repaid each month.
    # A loan of 6,000 DM over 24 months -> 250 DM/month.
    out["amount_per_month"] = out["credit_amount"] / out["duration_months"]

    # Loan size relative to age. We `.clip(lower=1)` to avoid divide-by-zero
    # in case any age came in as 0 (paranoia — the dataset has no zeros).
    out["amount_to_age"] = out["credit_amount"] / out["age_years"].clip(lower=1)

    # Boolean flags expressed as 0/1 ints (sklearn handles ints fine; using
    # ints rather than booleans avoids dtype quirks downstream).
    out["is_long_term"] = (out["duration_months"] >= 24).astype(int)
    out["is_high_installment"] = (out["installment_rate_pct"] >= 4).astype(int)
    out["has_no_checking"] = (
        out["checking_account_status"] == "no checking account"
    ).astype(int)

    return out


def build_preprocessor(
    df: pd.DataFrame,
) -> Tuple[ColumnTransformer, List[str]]:
    """Return a sklearn `ColumnTransformer` ready to fit on `df`.

    The caller is responsible for first running `add_derived_features` so the
    derived columns actually exist in `df` when this function inspects it.

    Returns
    -------
    pre : ColumnTransformer
        Unfitted transformer. Use it inside a sklearn Pipeline.
    feature_columns : list[str]
        The list of input columns the transformer will read from `df`.
        (Note: AFTER one-hot encoding the model sees more columns than this;
        use `get_feature_names()` for the post-encoding names.)
    """
    # The full numeric block = base numeric + derived ratios + derived flags.
    numeric = NUMERIC_BASE + DERIVED_NUMERIC + DERIVED_BOOL
    categorical = CATEGORICAL

    # Fail fast if any expected column is missing — that almost always means
    # the caller skipped `add_derived_features` or upstream data changed shape.
    missing = [c for c in numeric + categorical if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    # ColumnTransformer: applies the listed transformers to the listed columns
    # in parallel and concatenates the results into one output array.
    pre = ColumnTransformer(
        transformers=[
            # ("name", transformer, columns)
            ("num", StandardScaler(), numeric),
            (
                "cat",
                # handle_unknown="ignore": at prediction time, any category we
                #   didn't see in training becomes an all-zeros row — better
                #   than crashing.
                # sparse_output=False: return a dense numpy array, not a
                #   sparse matrix. Easier to debug; trivial memory cost here.
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical,
            ),
        ],
        # Any column NOT listed above is silently dropped from the output.
        # That's what we want — `default` is the target and shouldn't enter X.
        remainder="drop",
        # Use clean column names like "credit_amount" instead of "num__credit_amount".
        verbose_feature_names_out=False,
    )

    # Helper for callers that want to know what input columns were used.
    feature_columns = numeric + categorical
    return pre, feature_columns


def get_feature_names(pre: ColumnTransformer) -> List[str]:
    """Return the post-encoding feature names from a *fitted* preprocessor.

    After one-hot encoding, "purpose" becomes "purpose_car (new)",
    "purpose_education", etc. We need those names to label charts like
    feature-importance plots.
    """
    return list(pre.get_feature_names_out())
