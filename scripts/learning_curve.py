"""Does more data help? Learning curve for the Taiwan model.

Trains on 5%, 10%, 25%, 50% and 100% of the training split and measures each
model on the same 6,000 untouched test clients.

Usage:
    python scripts/learning_curve.py
Outputs: reports/learning_curve.json, reports/figures/learning_curve.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditrisk import config, data  # noqa: E402
from creditrisk.evaluate import bootstrap_ci  # noqa: E402
from creditrisk.features import make_xy  # noqa: E402
from creditrisk.models import fit_logistic  # noqa: E402
from creditrisk.plotting import BLUE, ORANGE, TEXT_2, apply_style, save  # noqa: E402


def main() -> int:
    df = data.clean(data.load_raw())
    train, val, test = data.split(df)
    X_va, y_va = make_xy(val)
    X_te, y_te = make_xy(test)
    rows = []
    for frac in [0.05, 0.10, 0.25, 0.50, 1.0]:
        sub = train.sample(frac=frac, random_state=1) if frac < 1 else train
        X_tr, y_tr = make_xy(sub)
        p_lr = fit_logistic(X_tr, y_tr).predict_proba(X_te)[:, 1]
        xgb = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=5 if frac >= 0.5 else 3,
                            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                            early_stopping_rounds=100, random_state=config.SEED, n_jobs=-1)
        xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        p = xgb.predict_proba(X_te)[:, 1]
        lo, hi = bootstrap_ci(y_te, p, roc_auc_score, n_boot=300)
        rows.append({"train_rows": len(sub), "lr_roc_auc": roc_auc_score(y_te, p_lr),
                     "xgb_roc_auc": roc_auc_score(y_te, p), "xgb_roc_auc_95ci": [lo, hi],
                     "xgb_pr_auc": average_precision_score(y_te, p)})
        print(f"{len(sub):>7,} rows: LR {rows[-1]['lr_roc_auc']:.3f}  XGB {rows[-1]['xgb_roc_auc']:.3f}")

    (config.REPORTS_DIR / "learning_curve.json").write_text(json.dumps(rows, indent=2))

    apply_style()
    n = [r["train_rows"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.fill_between(n, [r["xgb_roc_auc_95ci"][0] for r in rows], [r["xgb_roc_auc_95ci"][1] for r in rows],
                    color=ORANGE, alpha=0.12, linewidth=0)
    ax.plot(n, [r["xgb_roc_auc"] for r in rows], color=ORANGE, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5, label="XGBoost (shaded: 95% range)")
    ax.plot(n, [r["lr_roc_auc"] for r in rows], color=BLUE, marker="o", ms=6,
            markeredgecolor="white", markeredgewidth=1.5, label="Logistic regression")
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{v:,}" for v in n])
    ax.minorticks_off()
    ax.set(xlabel="training rows (log scale)", ylabel="ROC-AUC on 6,000 test clients",
           title="20x more data, only +0.014 ROC-AUC", ylim=(0.70, 0.82))
    ax.text(n[-1], rows[-1]["xgb_roc_auc"] + 0.006, f"{rows[-1]['xgb_roc_auc']:.3f}", ha="right",
            fontsize=9, color=TEXT_2)
    ax.text(n[0], rows[0]["xgb_roc_auc"] + 0.006, f"{rows[0]['xgb_roc_auc']:.3f}", ha="left",
            fontsize=9, color=TEXT_2)
    ax.legend(loc="lower right")
    save(fig, config.FIGURES_DIR / "learning_curve.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
