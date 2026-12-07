"""Feature engineering.

Every function here works on a DataFrame of ANY length, including a single
applicant from the Streamlit app, so training and scoring use exactly the same
code. This prevents "training/serving skew".

Meaning of the PAY_1..PAY_6 repayment-status codes (from the data dictionary
and the dataset's published discussion):
    -2 = no credit used that month
    -1 = paid in full
     0 = paid the minimum, rest rolled over (revolving credit)
   1-8 = payment is 1..8 months late
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

ENGINEERED_COLS = [
    "months_late_count",     # how many of the last 6 months were late
    "max_months_late",       # worst delay in the last 6 months
    "months_paid_full",      # how many months the bill was paid in full
    "months_no_use",         # how many months the card was not used
    "util_recent",           # latest bill / credit limit
    "util_avg_6m",           # average bill / limit over 6 months
    "util_max_6m",           # highest bill / limit over 6 months
    "pay_to_bill_ratio_6m",  # total paid / total billed (how much of the debt is repaid)
    "bill_growth",           # (latest bill - oldest bill) / limit: is debt growing?
    "pay_recent_to_limit",   # latest payment / limit
]

MODEL_FEATURES = config.RAW_INPUT_COLS + ENGINEERED_COLS

# Money columns are very skewed (a few clients owe ~1M NT$). The logistic
# regression uses a signed log transform for them; trees do not need it.
MONEY_COLS = ["LIMIT_BAL"] + config.BILL_COLS + config.PAY_AMT_COLS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pay = out[config.PAY_STATUS_COLS].to_numpy(dtype=float)
    bills = out[config.BILL_COLS].to_numpy(dtype=float)
    pays = out[config.PAY_AMT_COLS].to_numpy(dtype=float)
    limit = out["LIMIT_BAL"].to_numpy(dtype=float).clip(min=1.0)

    out["months_late_count"] = (pay >= 1).sum(axis=1)
    out["max_months_late"] = pay.clip(min=0).max(axis=1)
    out["months_paid_full"] = (pay == -1).sum(axis=1)
    out["months_no_use"] = (pay == -2).sum(axis=1)

    util = bills / limit[:, None]
    out["util_recent"] = util[:, 0]
    out["util_avg_6m"] = util.mean(axis=1)
    out["util_max_6m"] = util.max(axis=1)

    # Positive bills only: a negative bill means the client has a credit balance.
    billed = bills.clip(min=0).sum(axis=1)
    paid = pays.sum(axis=1)
    ratio = np.where(billed > 0, paid / np.maximum(billed, 1.0), 1.0)
    out["pay_to_bill_ratio_6m"] = ratio.clip(0, 2)   # cap extreme overpayers

    out["bill_growth"] = (bills[:, 0] - bills[:, 5]) / limit
    out["pay_recent_to_limit"] = pays[:, 0] / limit
    return out


def make_xy(df: pd.DataFrame):
    feats = add_features(df)
    return feats[MODEL_FEATURES], df[config.TARGET].to_numpy()
