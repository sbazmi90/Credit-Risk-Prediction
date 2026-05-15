"""
data_loader.py
--------------
Downloads the UCI "Statlog (German Credit Data)" dataset, parses it into a
clean pandas DataFrame with human-readable column names and decoded
categorical levels, and writes it to a local SQLite database.

Why this file exists
~~~~~~~~~~~~~~~~~~~~
The raw UCI file is hard to read: every column has a meaningless name like
"Attribute1" and every category is encoded as "A11", "A30", etc. This module
turns that raw mess into:
  * a pandas DataFrame with friendly column names ("credit_amount", "purpose"),
  * decoded category labels ("car (new)" instead of "A40"),
  * a 0/1 default flag (instead of the original 1/2 target),
  * a SQLite database with 3 ready-to-query analytical views.

Run as a script:
    python -m src.data_loader

Public API:
    download_raw(raw_dir)     -> Path to the raw german.data file
    load_clean()              -> pd.DataFrame with decoded values
    build_sqlite(df, db_path) -> writes DataFrame + analytical views to SQLite
"""
# `from __future__ import annotations` makes type hints lazy strings.
# It lets us write `def f(x: Path)` even on older Pythons without import errors.
from __future__ import annotations

# --- Standard library imports ------------------------------------------------
import logging                # built-in module for printing timestamped messages
import sqlite3                # built-in SQLite driver — no extra install needed
import urllib.request         # built-in HTTP downloader (used to grab the raw file)
from pathlib import Path      # modern, OS-agnostic file-path object

# --- Third-party imports -----------------------------------------------------
import pandas as pd           # the table/DataFrame library that powers everything

# Set up a logger so we get nicely formatted progress messages instead of bare prints.
# level=INFO means: show INFO, WARNING, ERROR (but hide DEBUG).
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# `__file__` is the path to this very .py file. `.resolve()` makes it absolute.
# `.parents[1]` walks two levels up: src/ -> project root.
# We compute paths relative to the project root so the script works no matter
# where the user runs it from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"            # where we cache the original UCI file
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"  # where the SQLite DB lives
DB_PATH = PROCESSED_DIR / "credit.db"              # full path to the SQLite database file

# Public URL of the dataset on the UCI machine learning repository.
# The file is plain text, ~80 KB, no auth required.
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
# The raw file has 20 features + 1 target, all space-separated, with NO header
# row. We provide column names ourselves. Codes are documented in `german.doc`
# on the UCI page — see https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data.
COLUMNS = [
    "checking_account_status",     # categorical — codes A11..A14
    "duration_months",             # numeric — loan length in months
    "credit_history",              # categorical — codes A30..A34
    "purpose",                     # categorical — codes A40..A410 (what the loan is for)
    "credit_amount",               # numeric — loan size in Deutsche Marks (DM)
    "savings_account",             # categorical — codes A61..A65
    "employment_since",            # categorical — codes A71..A75 (years at current job)
    "installment_rate_pct",        # numeric — monthly payment as % of disposable income
    "personal_status_sex",         # categorical — codes A91..A95 (combines sex + marital status)
    "other_debtors",               # categorical — codes A101..A103 (co-signers/guarantors)
    "residence_since",             # numeric — years at current address
    "property",                    # categorical — codes A121..A124 (what they own)
    "age_years",                   # numeric — applicant age
    "other_installment_plans",     # categorical — codes A141..A143 (other ongoing loans)
    "housing",                     # categorical — codes A151..A153 (rent/own/free)
    "existing_credits_at_bank",    # numeric — count of current loans at THIS bank
    "job",                         # categorical — codes A171..A174 (skill level)
    "dependents",                  # numeric — number of people depending on income
    "telephone",                   # categorical — codes A191..A192 (phone registered?)
    "foreign_worker",              # categorical — codes A201..A202
    "target",                      # the LABEL: 1 = good (paid back), 2 = bad (defaulted)
]

# Decoders: map the cryptic A-codes to human strings. This makes the DataFrame
# self-explanatory in a notebook AND makes the SQLite DB usable without the
# original codebook. Each inner dict turns one column's codes into readable text.
DECODE = {
    "checking_account_status": {
        "A11": "<0 DM",                              # overdrawn
        "A12": "0..200 DM",                          # small balance
        "A13": ">=200 DM / salary assignments",      # healthy balance
        "A14": "no checking account",                # doesn't bank with us
    },
    "credit_history": {
        "A30": "no credits / all paid",
        "A31": "all credits at this bank paid",
        "A32": "existing credits paid back duly till now",
        "A33": "delay in paying off in the past",
        "A34": "critical account / other credits existing",
    },
    "purpose": {
        "A40": "car (new)",
        "A41": "car (used)",
        "A42": "furniture/equipment",
        "A43": "radio/television",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A47": "vacation",
        "A48": "retraining",
        "A49": "business",
        "A410": "other",
    },
    "savings_account": {
        "A61": "<100 DM",
        "A62": "100..500 DM",
        "A63": "500..1000 DM",
        "A64": ">=1000 DM",
        "A65": "unknown / no savings account",
    },
    "employment_since": {
        "A71": "unemployed",
        "A72": "<1 year",
        "A73": "1..4 years",
        "A74": "4..7 years",
        "A75": ">=7 years",
    },
    "personal_status_sex": {
        "A91": "male: divorced/separated",
        "A92": "female: divorced/separated/married",
        "A93": "male: single",
        "A94": "male: married/widowed",
        "A95": "female: single",
    },
    "other_debtors": {
        "A101": "none",
        "A102": "co-applicant",
        "A103": "guarantor",
    },
    "property": {
        "A121": "real estate",
        "A122": "savings agreement / life insurance",
        "A123": "car or other",
        "A124": "unknown / no property",
    },
    "other_installment_plans": {
        "A141": "bank",
        "A142": "stores",
        "A143": "none",
    },
    "housing": {
        "A151": "rent",
        "A152": "own",
        "A153": "for free",
    },
    "job": {
        "A171": "unemployed / unskilled non-resident",
        "A172": "unskilled resident",
        "A173": "skilled employee / official",
        "A174": "management / self-employed / highly qualified",
    },
    "telephone": {
        "A191": "none",
        "A192": "yes, registered",
    },
    "foreign_worker": {
        "A201": "yes",
        "A202": "no",
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def download_raw(raw_dir: Path = RAW_DIR) -> Path:
    """Download `german.data` from UCI if it's not already on disk.

    Caching: if the file already exists locally and is non-empty, we skip the
    download. This makes re-runs of the pipeline fast and avoids hammering UCI.
    Returns the path to the local raw file.
    """
    # Make sure the directory exists; `parents=True` creates intermediate dirs,
    # `exist_ok=True` means "don't crash if it's already there".
    raw_dir.mkdir(parents=True, exist_ok=True)

    target = raw_dir / "german.data"

    # Cache check: if the file already exists and is not zero bytes, reuse it.
    if target.exists() and target.stat().st_size > 0:
        log.info("Raw file already present at %s (skipping download)", target)
        return target

    # Otherwise, fetch it from UCI. urlretrieve streams the response to disk.
    log.info("Downloading %s -> %s", DATA_URL, target)
    urllib.request.urlretrieve(DATA_URL, target)
    log.info("Downloaded %d bytes", target.stat().st_size)
    return target


def load_clean() -> pd.DataFrame:
    """Load the raw file, attach column names, decode A-codes, and build the
    binary default flag.

    Returns a fully cleaned DataFrame ready for feature engineering.
    """
    # Step 1: make sure the raw file is on disk (downloads it if missing).
    raw = download_raw()

    # Step 2: read the space-separated text file. `sep=r"\s+"` handles any run
    # of whitespace between fields. `header=None` because the file has no header
    # row, and `names=COLUMNS` supplies our friendly names.
    df = pd.read_csv(raw, sep=r"\s+", header=None, names=COLUMNS)

    # Step 3: replace each A-code with its human-readable label.
    # `.map(mapping)` returns NaN for any value not found in `mapping`, so we
    # `.fillna(df[col])` to keep already-decoded values untouched (safe noop).
    for col, mapping in DECODE.items():
        df[col] = df[col].map(mapping).fillna(df[col])

    # Step 4: build the model target. The original encoding is awkward
    # (1 = good, 2 = bad). Banks model "probability of default", so we want
    # 1 = bad / defaulted, 0 = good. (df["target"] == 2) gives a boolean Series;
    # .astype(int) turns it into 0/1.
    df["default"] = (df["target"] == 2).astype(int)
    df = df.drop(columns=["target"])  # drop the now-redundant raw target column

    # Step 5: sanity-check the data before handing it to downstream code.
    _validate(df)
    log.info("Clean DataFrame shape=%s default_rate=%.3f", df.shape, df["default"].mean())
    return df


def build_sqlite(df: pd.DataFrame, db_path: Path = DB_PATH) -> Path:
    """Write the clean DataFrame to SQLite and add a few analytical views.

    Why SQLite? It's a tiny, file-based SQL database that ships with Python.
    A recruiter can open the .db file, run SQL queries, and explore the data
    without installing anything else.
    """
    # Make sure the destination directory exists.
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Always start from a clean slate so re-running the script doesn't append
    # duplicate rows to the existing table.
    if db_path.exists():
        db_path.unlink()

    # `with sqlite3.connect(...)` automatically commits and closes the
    # connection when the block exits — even if an exception is raised.
    with sqlite3.connect(db_path) as con:
        # `.to_sql` writes the DataFrame as a single table called "loans".
        # `index=False` drops the pandas row index (we don't need it in SQL).
        df.to_sql("loans", con, index=False)

        # Now create a few VIEWs that pre-aggregate common questions a credit
        # analyst might ask. Note: "default" is a reserved SQL keyword, so we
        # quote it with double quotes to use it as a column name.
        con.executescript(
            """
            -- View 1: default rate by loan purpose. Helps spot which loan
            -- categories carry the most credit risk (e.g. cars vs. education).
            DROP VIEW IF EXISTS v_default_rate_by_purpose;
            CREATE VIEW v_default_rate_by_purpose AS
            SELECT purpose,
                   COUNT(*)                  AS n_loans,
                   SUM("default")            AS n_defaults,
                   ROUND(AVG("default"), 4)  AS default_rate
            FROM loans
            GROUP BY purpose
            ORDER BY default_rate DESC;

            -- View 2: default rate broken out by past credit history. Past
            -- behavior is one of the strongest predictors in credit modeling.
            DROP VIEW IF EXISTS v_default_rate_by_credit_history;
            CREATE VIEW v_default_rate_by_credit_history AS
            SELECT credit_history,
                   COUNT(*)                       AS n_loans,
                   ROUND(AVG("default"), 4)       AS default_rate,
                   ROUND(AVG(credit_amount), 0)   AS avg_amount
            FROM loans
            GROUP BY credit_history
            ORDER BY default_rate DESC;

            -- View 3: default rate by age band. We bucket ages with a CASE
            -- expression so each row is one age group, not one applicant.
            DROP VIEW IF EXISTS v_default_rate_by_age_band;
            CREATE VIEW v_default_rate_by_age_band AS
            SELECT CASE
                       WHEN age_years < 25 THEN '<25'
                       WHEN age_years < 35 THEN '25-34'
                       WHEN age_years < 50 THEN '35-49'
                       ELSE '50+'
                   END                       AS age_band,
                   COUNT(*)                  AS n_loans,
                   ROUND(AVG("default"), 4)  AS default_rate
            FROM loans
            GROUP BY age_band
            ORDER BY default_rate DESC;
            """
        )
    log.info("SQLite DB written to %s", db_path)
    return db_path


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------
def _validate(df: pd.DataFrame) -> None:
    """Cheap sanity checks. If any of these fail, the upstream data has
    changed or the parsing logic is broken — better to crash loudly here than
    to silently train a model on garbage.
    """
    # The UCI page documents exactly 1,000 rows.
    assert len(df) == 1000, f"Expected 1000 rows, got {len(df)}"
    # The dataset has no missing values; if we see any, something went wrong
    # in parsing (e.g. wrong separator).
    assert df.isna().sum().sum() == 0, "Unexpected NaN values"
    # Target must be strictly 0 or 1 after our transformation.
    assert df["default"].isin([0, 1]).all(), "Target must be 0/1"
    # The documented prevalence is 30% bad loans. A mismatch usually means the
    # raw file was truncated or corrupted mid-download.
    expected_default_rate = 0.30
    assert abs(df["default"].mean() - expected_default_rate) < 1e-6, (
        f"Default rate {df['default'].mean():.4f} != 0.30; data may be corrupted"
    )


# ---------------------------------------------------------------------------
# CLI: lets you run `python -m src.data_loader` to materialise the data and DB
# without touching the rest of the training pipeline.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_clean()         # download + clean
    build_sqlite(df)          # persist to SQLite with analytical views
    # Quick visual confirmation in the terminal.
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Default rate: {df['default'].mean():.3f}")
    print(f"\nSQLite DB: {DB_PATH}")
