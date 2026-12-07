"""Evaluation charts (ROC, precision-recall, calibration, cost, fairness)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config
from .evaluate import calibration_points, cost_curve
from .plotting import AQUA, BLUE, GRAY, LABEL_BOX, MODEL_COLORS, ORANGE, TEXT_2, apply_style, save


def roc_pr(y_true, scores: dict, metrics: dict, filename="roc_pr_curves.png"):
    apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        a1.plot(fpr, tpr, color=MODEL_COLORS[name], label=f"{name}  AUC {metrics[name]['roc_auc']:.3f}")
        p, r, _ = precision_recall_curve(y_true, s)
        a2.plot(r, p, color=MODEL_COLORS[name], label=f"{name}  AP {metrics[name]['pr_auc']:.3f}")
    a1.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    a1.set(xlabel="false positive rate (good customers rejected)",
           ylabel="true positive rate (defaults caught)", title="ROC curve (test set)")
    base = float(np.mean(y_true))
    a2.axhline(base, color=GRAY, lw=1, ls="--")
    a2.text(0.02, base + 0.015, f"random model = {base:.2f}", ha="left", va="bottom", fontsize=8,
            color=TEXT_2, bbox=LABEL_BOX)
    a2.set(xlabel="recall (defaults caught)", ylabel="precision (rejections that were right)",
           title="Precision–recall curve (test set)", ylim=(0, 1))
    a1.legend(loc="lower right"); a2.legend(loc="upper right")
    save(fig, config.FIGURES_DIR / filename)


def calibration(y_true, scores: dict, filename="calibration.png", n_bins=10):
    apply_style()
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="perfect calibration")
    for name, s in scores.items():
        mp, fp = calibration_points(y_true, s, n_bins=n_bins)
        ax.plot(mp, fp, color=MODEL_COLORS[name], marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1.5, label=name)
    ax.set(xlabel="predicted probability of default", ylabel="actual default rate",
           title=f"Calibration (test set, {n_bins} equal-size bins)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    save(fig, config.FIGURES_DIR / filename)


def cost(y_val, s_val, threshold):
    apply_style()
    t, c = cost_curve(y_val, s_val)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(t, c, color=ORANGE)
    ax.axvline(threshold, color=TEXT_2, lw=1, ls="--")
    ax.text(threshold + 0.01, c.max() * 0.95, f"lowest cost at {threshold:.2f}",
            fontsize=9, color=TEXT_2)
    ax.axvline(0.5, color=GRAY, lw=1, ls=":")
    ax.text(0.51, c.max() * 0.80, "default 0.50", fontsize=9, color=TEXT_2)
    ax.set(xlabel="decision threshold (reject if risk ≥ threshold)",
           ylabel="expected cost per applicant",
           title=f"Choosing the threshold by cost (validation set, FN={config.COST_FN:g}, FP={config.COST_FP:g})")
    save(fig, config.FIGURES_DIR / "cost_vs_threshold.png")


def fairness(audit: dict, filename="fairness_by_group.png"):
    """Approval rate and false-rejection rate (FPR) per group, one panel per attribute."""
    apply_style()
    fig, axes = plt.subplots(1, len(audit), figsize=(4 * len(audit), 3.8), sharey=True)
    titles = {"sex": "Sex", "marriage": "Marital status", "age_band": "Age", "foreign_worker": "Foreign worker"}
    for ax, (attr, res) in zip(axes, audit.items()):
        rows = res["table"]
        x = np.arange(len(rows))
        w = 0.38
        appr = [r["approval_rate"] for r in rows]
        fpr = [r["fpr"] for r in rows]
        ax.bar(x - w / 2, appr, w, color=BLUE, edgecolor="white", linewidth=2, label="approval rate")
        ax.bar(x + w / 2, fpr, w, color=AQUA, edgecolor="white", linewidth=2,
               label="good payers wrongly rejected (FPR)")
        for xi, a, f in zip(x, appr, fpr):
            ax.text(xi - w / 2, a + 0.01, f"{a:.0%}", ha="center", fontsize=8, color=TEXT_2)
            ax.text(xi + w / 2, f + 0.01, f"{f:.0%}", ha="center", fontsize=8, color=TEXT_2)
        ax.set_xticks(x, [f"{r['group']}\n(n={r['n']:,})" for r in rows], fontsize=8)
        ax.set_title(f"{titles[attr]}  ·  DI ratio {res['disparate_impact_ratio']:.2f}")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
    fig.suptitle("Fairness check on the test set (XGBoost at the chosen threshold)",
                 x=0.01, y=1.06, ha="left", fontweight="bold")
    save(fig, config.FIGURES_DIR / filename)
