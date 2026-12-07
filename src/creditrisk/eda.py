"""Exploratory data analysis: a few charts and a summary dict for the report.

Only the TRAINING split is used, so nothing about the test set leaks into
our decisions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config
from .features import add_features
from .plotting import BLUE, GRAY, LABEL_BOX, TEXT_2, apply_style, save


def _rate_bar(ax, labels, rates, counts, base_rate, title, xlabel):
    x = np.arange(len(labels))
    ax.bar(x, rates, color=BLUE, width=0.7, edgecolor="white", linewidth=2)
    ax.axhline(base_rate, color=GRAY, lw=1.2, ls="--")
    # Put the "overall" label at whichever end has a bar below the line.
    right = list(rates)[-1] < base_rate
    ax.text(len(labels) - 0.55 if right else -0.45, base_rate + 0.012, f"overall {base_rate:.0%}",
            color=TEXT_2, ha="right" if right else "left", va="bottom", fontsize=9, bbox=LABEL_BOX)
    ax.set_xticks(x, labels)
    ax.set_ylabel("default rate")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    for xi, r, n in zip(x, rates, counts):
        ax.text(xi, r + 0.01, f"{r:.0%}", ha="center", va="bottom", fontsize=8, color=TEXT_2)
    ax.grid(axis="x", visible=False)


def run_eda(train: pd.DataFrame) -> dict:
    apply_style()
    fig_dir = config.FIGURES_DIR
    df = add_features(train)
    base = df[config.TARGET].mean()

    # 1) Default rate by most recent repayment status
    status = df["PAY_1"].clip(upper=4)
    grp = df.groupby(status)[config.TARGET].agg(["mean", "size"])
    names = {-2: "no use", -1: "paid\nfull", 0: "min.\npaid", 1: "1 mo\nlate",
             2: "2 mo\nlate", 3: "3 mo\nlate", 4: "4+ mo\nlate"}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _rate_bar(ax, [names[i] for i in grp.index], grp["mean"], grp["size"], base,
              "Late last month → much more likely to default", "repayment status, most recent month")
    save(fig, fig_dir / "eda_default_by_pay_status.png")

    # 2) Default rate by credit limit band
    bands = pd.qcut(df["LIMIT_BAL"], 5)
    grp2 = df.groupby(bands, observed=True)[config.TARGET].agg(["mean", "size"])
    labels2 = [f"{int(iv.left/1000)}k–{int(iv.right/1000)}k" for iv in grp2.index]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _rate_bar(ax, labels2, grp2["mean"], grp2["size"], base,
              "Lower credit limits default more often", "credit limit (NT$), 5 equal-size groups")
    save(fig, fig_dir / "eda_default_by_limit.png")

    # 3) Class balance
    counts = df[config.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 2.4))
    ax.barh(["paid (0)", "default (1)"], counts.values, color=[GRAY, BLUE],
            edgecolor="white", linewidth=2, height=0.6)
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v:,} ({v / counts.sum():.1%})", va="center", fontsize=9, color=TEXT_2)
    ax.set_title("Class imbalance: about 1 in 4.5 clients default")
    ax.set_xlim(0, counts.max() * 1.35)
    ax.grid(axis="y", visible=False)
    save(fig, fig_dir / "eda_class_balance.png")

    # Numbers for the report
    corr = (df.select_dtypes("number").drop(columns=[config.TARGET])
              .corrwith(df[config.TARGET]).sort_values(key=np.abs, ascending=False))
    return {
        "n_train": int(len(df)),
        "default_rate": float(base),
        "default_rate_by_pay1": {str(k): float(v) for k, v in grp["mean"].items()},
        "default_rate_by_limit_band": dict(zip(labels2, map(float, grp2["mean"]))),
        "top_correlations_with_default": {k: float(v) for k, v in corr.head(10).items()},
        "negative_bill_share": float((df[config.BILL_COLS] < 0).any(axis=1).mean()),
    }
