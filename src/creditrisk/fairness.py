"""A simple fairness audit across sex, marital status and age.

The model never sees these columns. But "fairness through unawareness" is
not enough: other features (credit limit, bill amounts) can act as proxies.
So we check the OUTCOMES for each group:

* selection rate  : share of the group that the model rejects (flags as risky)
* TPR (recall)    : of the real defaulters in the group, how many we catch
* FPR             : of the good payers in the group, how many we wrongly reject
                    (this is the harm to good customers)
* ROC-AUC         : how well the score ranks people inside the group

Summary ratios:
* disparate impact ratio = lowest approval rate / highest approval rate.
  The US "four-fifths rule" says below 0.80 deserves a closer look.
* FPR gap = biggest difference in FPR between groups. This is "equal
  opportunity" from the applicant's side: good payers in every group should
  have the same chance of being approved.
* TPR gap = biggest difference in how well we catch defaulters per group.
* calibration gap = biggest |mean predicted risk - actual default rate|.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 39, 49, 200], labels=["21-29", "30-39", "40-49", "50+"])


def group_table(y_true, y_score, groups: pd.Series, threshold: float) -> pd.DataFrame:
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    y_pred = y_score >= threshold
    rows = []
    for g in groups.dropna().unique():
        m = (groups == g).to_numpy()
        yt, yp, ys = y_true[m], y_pred[m], y_score[m]
        pos, neg = yt == 1, yt == 0
        rows.append({
            "group": str(g),
            "n": int(m.sum()),
            "actual_default_rate": float(yt.mean()),
            "mean_predicted_risk": float(ys.mean()),
            "rejection_rate": float(yp.mean()),
            "approval_rate": float(1 - yp.mean()),
            "tpr": float(yp[pos].mean()) if pos.any() else np.nan,
            "fpr": float(yp[neg].mean()) if neg.any() else np.nan,
            "roc_auc": float(roc_auc_score(yt, ys)) if pos.any() and neg.any() else np.nan,
        })
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def audit(df_test: pd.DataFrame, y_score, threshold: float) -> dict:
    y_true = df_test[config.TARGET].to_numpy()
    attrs = {
        "sex": df_test["SEX"].map(config.SEX_LABELS),
        "marriage": df_test["MARRIAGE"].map(config.MARRIAGE_LABELS),
        "age_band": age_band(df_test["AGE"]),
    }
    out = {}
    for name, groups in attrs.items():
        tbl = group_table(y_true, y_score, groups, threshold)
        out[name] = {
            "table": tbl.to_dict(orient="records"),
            "disparate_impact_ratio": float(tbl["approval_rate"].min() / tbl["approval_rate"].max()),
            "fpr_gap": float(tbl["fpr"].max() - tbl["fpr"].min()),
            "tpr_gap": float(tbl["tpr"].max() - tbl["tpr"].min()),
            "calibration_gap": float(
                (tbl["mean_predicted_risk"] - tbl["actual_default_rate"]).abs().max()
            ),
        }
    return out
