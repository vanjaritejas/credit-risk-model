"""Plain-language layer for non-technical users.

* `answers_to_row` turns six simple answers into the 23 raw inputs the model
  expects (6 months of status, bills and payments). It is an approximation:
  it assumes the bill and the payment were about the same every month.
* `risk_band` maps a probability to Low / Medium / High, using the same
  cut-offs as the lending policy (approve / refer / decline).
* `friendly_factors` turns SHAP values into short everyday phrases.
"""

from __future__ import annotations

import pandas as pd

LAST_MONTH_OPTIONS = {
    "Paid in full": -1,
    "Paid the minimum": 0,
    "1 month late": 1,
    "2+ months late": 2,
    "Card not used": -2,
}

HIGH_FROM = 0.35


def answers_to_row(limit: float, bill: float, paid: float, last_month: str,
                   late_count: int, education: int) -> dict:
    """Build one applicant row from six simple answers."""
    status_1 = LAST_MONTH_OPTIONS[last_month]
    late_1 = status_1 >= 1
    late_count = int(max(0, min(6, late_count)))
    if late_1:
        late_count = max(late_count, 1)          # last month already counts as late
    other_late = late_count - (1 if late_1 else 0)
    other_delay = 2 if status_1 >= 2 else 1

    if bill <= 0:
        on_time_status = -2                      # nothing billed: card not used
    elif paid >= bill:
        on_time_status = -1                      # paid in full
    else:
        on_time_status = 0                       # paid part / the minimum

    row = {"LIMIT_BAL": float(limit), "EDUCATION": int(education), "PAY_1": status_1}
    for m in range(2, 7):                        # months 2..6: put late months first (most recent)
        row[f"PAY_{m}"] = other_delay if (m - 2) < other_late else on_time_status
    for m in range(1, 7):
        row[f"BILL_AMT{m}"] = float(bill)
        row[f"PAY_AMT{m}"] = float(paid)
    return row


def risk_band(p: float, medium_from: float, high_from: float = HIGH_FROM) -> str:
    if p < medium_from:
        return "Low"
    if p < high_from:
        return "Medium"
    return "High"


HISTORY = {"months_late_count", "max_months_late", "months_paid_full", "months_no_use"}
PAYMENTS = {"pay_recent_to_limit", "pay_to_bill_ratio_6m"}
BILL = {"util_recent", "util_avg_6m", "util_max_6m", "bill_growth"}


def _topic(feature: str) -> str:
    """Related features are grouped into one everyday topic."""
    if feature in HISTORY or (feature.startswith("PAY_") and not feature.startswith("PAY_AMT")):
        return "history"
    if feature in PAYMENTS or feature.startswith("PAY_AMT"):
        return "payments"
    if feature in BILL or feature.startswith("BILL_AMT"):
        return "bill"
    if feature == "LIMIT_BAL":
        return "limit"
    return "education"


def _topic_phrase(topic: str, f: pd.Series) -> str:
    if topic == "history":
        n = int(f["months_late_count"])
        if f["PAY_1"] >= 1:
            return f"last month's payment was late ({n} late payment{'s' if n > 1 else ''} in 6 months)"
        if n > 0:
            return f"{n} late payment{'s' if n > 1 else ''} in the last 6 months"
        if f["months_paid_full"] >= 3:
            return "bills paid in full and never late"
        return "no late payments in the last 6 months"
    if f["BILL_AMT1"] <= 0 and topic in ("payments", "bill"):
        return "no recent bills or payments on the card"
    if topic == "payments":
        return (f"monthly payments of NT$ {f['PAY_AMT1']:,.0f} "
                f"(about {100 * min(f['pay_to_bill_ratio_6m'], 1):.0f}% of the bill)")
    if topic == "bill":
        return f"a monthly bill of NT$ {f['BILL_AMT1']:,.0f} ({100 * f['util_recent']:.0f}% of the limit)"
    if topic == "limit":
        return f"a credit limit of NT$ {f['LIMIT_BAL']:,.0f}"
    return "education level"


def friendly_factors(contrib: pd.Series, feats: pd.Series, min_abs: float = 0.03) -> pd.Series:
    """Sum SHAP values per everyday topic. Positive = raises risk. Index = phrase."""
    grouped = contrib.groupby([_topic(f) for f in contrib.index]).sum()
    grouped.index = [_topic_phrase(t, feats) for t in grouped.index]
    grouped = grouped.groupby(level=0).sum()
    return grouped[grouped.abs() >= min_abs]


def what_ifs(answers: dict, score) -> list[dict]:
    """Re-score the same account with one habit changed.

    `answers` holds the keyword arguments of `answers_to_row`; `score(row)` returns a
    probability. Only changes that apply to this account are returned, biggest
    risk reduction first.
    """
    a = dict(answers)
    out = []
    if a["late_count"] > 0 or LAST_MONTH_OPTIONS[a["last_month"]] >= 1:
        out.append(("no late payments", {**a, "late_count": 0, "last_month":
                    "Paid the minimum" if a["paid"] < a["bill"] else "Paid in full"}))
    if 0 < a["paid"] < a["bill"]:
        out.append(("the full bill paid each month", {**a, "paid": a["bill"]}))
    if a["limit"] > 0 and a["bill"] > 0.3 * a["limit"]:
        out.append(("less than 30% of the limit used", {**a, "bill": 0.3 * a["limit"],
                                                       "paid": min(a["paid"], 0.3 * a["limit"])}))
    res = [{"change": name, "p": float(score(answers_to_row(**alt)))} for name, alt in out]
    return sorted(res, key=lambda r: r["p"])
