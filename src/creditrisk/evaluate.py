"""Evaluation for an imbalanced classification problem.

Accuracy is misleading here: a model that approves everyone is 78% "accurate"
and catches zero defaults. So we report:

* ROC-AUC  : how well the score RANKS defaulters above non-defaulters.
* PR-AUC   : precision vs recall. It focuses on the rare class (defaults).
             A random model scores about the default rate (~0.22).
* Brier score and calibration: are the probabilities honest?
* Recall / precision / approval rate at the chosen threshold.
* Expected business cost, using the FN and FP costs in config.py.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

from . import config


def expected_cost(y_true, y_score, threshold, cost_fn=config.COST_FN, cost_fp=config.COST_FP):
    """Average cost per applicant if we reject everyone with score >= threshold."""
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return (fn * cost_fn + fp * cost_fp) / len(y_true)


def cost_curve(y_true, y_score, cost_fn=config.COST_FN, cost_fp=config.COST_FP):
    thresholds = np.round(np.arange(0.01, 0.991, 0.01), 2)
    costs = np.array([expected_cost(y_true, y_score, t, cost_fn, cost_fp) for t in thresholds])
    return thresholds, costs


def choose_threshold(y_true, y_score, cost_fn=config.COST_FN, cost_fp=config.COST_FP):
    """Pick the threshold with the lowest expected cost on the VALIDATION set.

    Theory says that with perfectly calibrated probabilities the best threshold is
    cost_fp / (cost_fp + cost_fn) = 1 / (1 + 5) = 0.167. We search for it
    empirically because no model is perfectly calibrated.
    """
    thresholds, costs = cost_curve(y_true, y_score, cost_fn, cost_fp)
    return float(thresholds[int(np.argmin(costs))])


def threshold_metrics(y_true, y_score, threshold):
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "recall": tp / (tp + fn) if tp + fn else 0.0,          # share of defaulters we catch
        "precision": tp / (tp + fp) if tp + fp else 0.0,       # share of rejections that were right
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,  # good customers wrongly rejected
        "approval_rate": float((y_pred == 0).mean()),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "expected_cost_per_applicant": expected_cost(y_true, y_score, threshold),
    }


def expected_calibration_error(y_true, y_score, n_bins=10):
    """Average gap between predicted probability and observed default rate (quantile bins)."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    edges = np.quantile(y_score, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, y_score, side="right") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y_score[m].mean() - y_true[m].mean())
    return float(ece)


def bootstrap_ci(y_true, y_score, metric, n_boot=1000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y_true[i].min() == y_true[i].max():
            continue
        vals.append(metric(y_true[i], y_score[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(y_true, y_score, threshold, with_ci=True):
    out = {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
        "ece": expected_calibration_error(y_true, y_score),
        "base_rate": float(np.mean(y_true)),
        "at_chosen_threshold": threshold_metrics(y_true, y_score, threshold),
        "at_0.5": threshold_metrics(y_true, y_score, 0.5),
    }
    if with_ci:
        out["roc_auc_95ci"] = bootstrap_ci(y_true, y_score, roc_auc_score)
        out["pr_auc_95ci"] = bootstrap_ci(y_true, y_score, average_precision_score)
    return out


def calibration_points(y_true, y_score, n_bins=10):
    frac_pos, mean_pred = calibration_curve(y_true, y_score, n_bins=n_bins, strategy="quantile")
    return mean_pred, frac_pos
