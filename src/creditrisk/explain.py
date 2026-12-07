"""Explainability with SHAP.

SHAP splits each prediction into "how much each feature pushed the risk up
or down". This matters in lending: when a bank rejects an applicant it
usually has to give the main reasons (in the US these are "adverse action
reasons", required by ECOA / Regulation B).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from xgboost import DMatrix

from . import config
from .plotting import ORANGE, TEXT_2, apply_style, save

# Plain-English names for the app and the charts.
FEATURE_DESCRIPTIONS = {
    "LIMIT_BAL": "Credit limit",
    "EDUCATION": "Education level",
    **{f"PAY_{i}": f"Repayment status, {i} month(s) ago" for i in range(1, 7)},
    **{f"BILL_AMT{i}": f"Bill amount, {i} month(s) ago" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"Amount paid, {i} month(s) ago" for i in range(1, 7)},
    "months_late_count": "Number of late months (last 6)",
    "max_months_late": "Worst delay in months (last 6)",
    "months_paid_full": "Months paid in full (last 6)",
    "months_no_use": "Months card not used (last 6)",
    "util_recent": "Credit used, latest month (bill / limit)",
    "util_avg_6m": "Average credit used (bill / limit)",
    "util_max_6m": "Highest credit used (bill / limit)",
    "pay_to_bill_ratio_6m": "Share of bills repaid (6 months)",
    "bill_growth": "Debt growth over 6 months (vs limit)",
    "pay_recent_to_limit": "Latest payment vs limit",
}


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """SHAP values in log-odds units (rows x features)."""
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X)


def contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    """Fast exact TreeSHAP from XGBoost itself (no shap package needed).

    Returns one row per applicant; the last column 'bias' is the base value.
    Used by the Streamlit app.
    """
    booster = model.get_booster()
    contrib = booster.predict(DMatrix(X), pred_contribs=True)
    return pd.DataFrame(contrib, columns=list(X.columns) + ["bias"], index=X.index)


def global_importance(sv: np.ndarray, columns) -> pd.Series:
    return pd.Series(np.abs(sv).mean(axis=0), index=columns).sort_values(ascending=False)


def make_shap_figures(model, X: pd.DataFrame, max_rows: int = 2000) -> pd.Series:
    apply_style()
    Xs = X.sample(min(max_rows, len(X)), random_state=config.SEED)
    sv = shap_values(model, Xs)
    imp = global_importance(sv, Xs.columns)

    # Bar chart: mean |SHAP| for top 12 features
    top = imp.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh([FEATURE_DESCRIPTIONS.get(c, c) for c in top.index], top.values,
            color=ORANGE, edgecolor="white", linewidth=2, height=0.7)
    ax.set_xlabel("mean |SHAP value| (impact on log-odds of default)")
    ax.set_title("What drives the XGBoost risk score")
    ax.grid(axis="y", visible=False)
    save(fig, config.FIGURES_DIR / "shap_importance_bar.png")

    # Beeswarm: direction of each feature's effect
    shap.summary_plot(sv, Xs, max_display=12, show=False, plot_size=(8, 5.5))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP summary: red = high feature value, blue = low", loc="left",
                          fontsize=12, fontweight="bold")
    fig.axes[0].tick_params(colors=TEXT_2)
    save(fig, config.FIGURES_DIR / "shap_beeswarm.png")
    return imp
