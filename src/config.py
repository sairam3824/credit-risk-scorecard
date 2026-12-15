"""Central configuration for the Credit Risk Scorecard project.

Every path, random seed, modelling convention and business assumption used by the
pipeline is defined here so that results are reproducible and assumptions are
auditable in a single place.
"""
from __future__ import annotations

import logging
from pathlib import Path

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"            # symlink to ../Dataset; raw files are never modified
PROCESSED_DIR = DATA_DIR / "processed"  # parquet caches of raw tables + train/valid splits
FEATURES_DIR = DATA_DIR / "features"    # engineered customer-level feature tables
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

for _d in (PROCESSED_DIR, FEATURES_DIR, MODELS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_FILES = {
    "application_train": "application_train.csv",
    "application_test": "application_test.csv",
    "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv",
    "previous_application": "previous_application.csv",
    "pos_cash": "POS_CASH_balance.csv",
    "installments": "installments_payments.csv",
    "credit_card": "credit_card_balance.csv",
    "columns_description": "HomeCredit_columns_description.csv",
}

# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
RANDOM_SEED = 42
VALID_SIZE = 0.30      # stratified hold-out share of application_train
N_CV_FOLDS = 5
N_JOBS = -1

# --------------------------------------------------------------------------------------
# Modelling conventions
# --------------------------------------------------------------------------------------
ID_COL = "SK_ID_CURR"
TARGET = "TARGET"     # 1 = payment difficulties ("bad"), 0 = repaid ("good")

# Sentinel used by Home Credit for "not applicable" day counts (≈1000 years).
DAYS_ANOMALY = 365243

# Variables never allowed into the scorecard.
#  - identifiers carry no information
#  - protected / fair-lending sensitive attributes (gender, marital status) are excluded
#    from the decision model even if predictive; they are analysed only in EDA
#  - process artefacts (weekday / hour the application started) have no causal credit
#    meaning and are operationally unstable
EXCLUDE_FROM_MODEL = [
    "SK_ID_CURR",
    "CODE_GENDER",
    "NAME_FAMILY_STATUS",
    "WEEKDAY_APPR_PROCESS_START",
    "HOUR_APPR_PROCESS_START",
]

# Excluded from the *scorecard* only (still available to the XGBoost challenger):
#  - raw DAYS_* columns duplicated by business-friendly YEARS versions (identical ranking)
#  - opaque combinations of external scores (min/max/product/std); the scorecard keeps the
#    individual external scores and their simple average, which are explainable to applicants
SCORECARD_ONLY_EXCLUDE = {
    "DAYS_BIRTH": "Duplicate of AGE_YEARS (same information, less readable)",
    "DAYS_EMPLOYED": "Duplicate of EMPLOYMENT_YEARS (same information, less readable)",
    "DAYS_REGISTRATION": "Duplicate of REGISTRATION_YEARS",
    "DAYS_ID_PUBLISH": "Duplicate of ID_PUBLISH_YEARS",
    "DAYS_LAST_PHONE_CHANGE": "Duplicate of PHONE_CHANGE_YEARS",
    "EXT_SOURCE_MIN": "Opaque external-score combination (kept for XGBoost only)",
    "EXT_SOURCE_MAX": "Opaque external-score combination (kept for XGBoost only)",
    "EXT_SOURCE_PROD": "Opaque external-score combination (kept for XGBoost only)",
    "EXT_SOURCE_STD": "Opaque external-score combination (kept for XGBoost only)",
}

# --------------------------------------------------------------------------------------
# WoE / IV binning
# --------------------------------------------------------------------------------------
WOE_SMOOTHING = 0.5          # Laplace-style pseudo-count added to good/bad counts per bin
FINE_BINS = 20               # initial quantile bins (fine classing)
MAX_BINS = 8                 # maximum number of coarse bins
MIN_BIN_SHARE = 0.05         # min share of the training population per non-missing bin
MIN_MISSING_SHARE = 0.005    # missing bins smaller than this are merged with the closest-risk bin
RARE_CATEGORY_SHARE = 0.01   # categories below this share are pooled into "OTHER"

# IV interpretation (indicative only)
IV_BANDS = [(0.02, "Not useful"), (0.10, "Weak"), (0.30, "Medium"), (0.50, "Strong"),
            (float("inf"), "Suspicious (check leakage)")]

# --------------------------------------------------------------------------------------
# Feature selection
# --------------------------------------------------------------------------------------
IV_MIN = 0.02
IV_LEAKAGE_FLAG = 0.50
MAX_MISSING_SHARE = 0.95     # drop features missing for > 95% of applicants
CORR_THRESHOLD = 0.70        # |Pearson| between WoE variables
VIF_THRESHOLD = 5.0
P_VALUE_THRESHOLD = 0.05
MAX_MODEL_FEATURES = 18      # parsimony cap for the scorecard
MIN_AIC_GAIN = 20.0          # minimum AIC improvement for a variable to enter stepwise

# --------------------------------------------------------------------------------------
# Score scaling (higher score = lower risk)
#   Score = Offset + Factor * ln(odds_good:bad)
#   Factor = PDO / ln(2);  Offset = BASE_SCORE - Factor * ln(BASE_ODDS)
# --------------------------------------------------------------------------------------
BASE_SCORE = 600
BASE_ODDS = 50.0       # good:bad odds of 50:1 at 600 points
PDO = 20

# --------------------------------------------------------------------------------------
# XGBoost
# --------------------------------------------------------------------------------------
XGB_N_SEARCH_ITER = 10
XGB_EARLY_STOPPING = 100
XGB_MAX_ROUNDS = 3000

# --------------------------------------------------------------------------------------
# Stability
# --------------------------------------------------------------------------------------
PSI_BINS = 10
PSI_BANDS = [(0.10, "Stable"), (0.25, "Moderate shift"), (float("inf"), "Significant shift")]

# --------------------------------------------------------------------------------------
# Cut-off strategy (no monetary data is available -> proxy metrics only)
# --------------------------------------------------------------------------------------
# Relative cost of approving one bad applicant vs. the foregone value of rejecting one
# good applicant. Purely an *assumption* used for a transparent proxy "net value"
# metric and tested via sensitivity analysis; it is NOT a profitability estimate.
BAD_TO_GOOD_COST_RATIOS = [3, 5, 8, 12]
DEFAULT_COST_RATIO = 5

STRATEGY_APPROVAL_TARGETS = {"Conservative": 0.60, "Balanced": 0.75, "Growth-oriented": 0.90}


def get_logger(name: str) -> logging.Logger:
    """Return a module logger with a consistent format (configured once)."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    return logging.getLogger(name)
