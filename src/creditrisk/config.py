"""Project-wide settings: paths, random seed, and business cost assumptions."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "data" / "raw" / "default_credit_card_clients.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_BUNDLE = MODELS_DIR / "credit_risk_bundle.joblib"
METRICS_JSON = REPORTS_DIR / "metrics.json"

SEED = 42
TARGET = "default"

# --- Business cost assumptions (relative units, per applicant) -------------
# False negative = we APPROVE someone who then DEFAULTS.
#   We lose part of the money we lent (loss given default x exposure).
# False positive = we REJECT someone who would have PAID.
#   We lose the interest/fee profit we would have earned from a good customer.
# In consumer credit a missed default usually costs several times more than a
# lost good customer. We assume 5 : 1. Change these numbers to match your bank.
COST_FN = 5.0
COST_FP = 1.0

# --- Columns ----------------------------------------------------------------
# Protected / sensitive attributes. They are NOT used as model inputs
# (US fair-lending law, e.g. ECOA, forbids using sex and marital status in
# credit decisions, and restricts the use of age). We keep them only to
# AUDIT the model for bias afterwards.
SENSITIVE_COLS = ["SEX", "MARRIAGE", "AGE"]

PAY_STATUS_COLS = [f"PAY_{i}" for i in range(1, 7)]   # 1 = most recent month (Sep 2005)
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

# Raw columns an applicant record must have (what the app asks for).
RAW_INPUT_COLS = ["LIMIT_BAL", "EDUCATION"] + PAY_STATUS_COLS + BILL_COLS + PAY_AMT_COLS

SEX_LABELS = {1: "male", 2: "female"}
MARRIAGE_LABELS = {1: "married", 2: "single", 3: "other"}
EDUCATION_LABELS = {1: "graduate school", 2: "university", 3: "high school", 4: "other"}
