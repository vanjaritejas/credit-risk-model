"""Train, evaluate, explain and audit the credit risk models, end to end.

Usage:
    python scripts/download_data.py   # once
    python scripts/train.py

Outputs:
    models/credit_risk_bundle.joblib  model + threshold + metadata (used by the app)
    reports/metrics.json              all numbers
    reports/figures/*.png             charts
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditrisk import config, data, eda, evaluate, explain, fairness, figures  # noqa: E402
from creditrisk.features import MODEL_FEATURES, make_xy  # noqa: E402
from creditrisk.models import fit_logistic, fit_xgboost  # noqa: E402


def pct(x):
    return f"{100 * x:.1f}%"


def main() -> int:
    t0 = time.time()
    np.random.seed(config.SEED)

    print("1) Load and clean data")
    df = data.clean(data.load_raw())
    train, val, test = data.split(df)
    print(f"   rows: train={len(train):,}  val={len(val):,}  test={len(test):,}  "
          f"default rate={df[config.TARGET].mean():.3f}")

    print("2) EDA (training split only)")
    eda_summary = eda.run_eda(train)

    X_tr, y_tr = make_xy(train)
    X_va, y_va = make_xy(val)
    X_te, y_te = make_xy(test)
    print(f"   {len(MODEL_FEATURES)} model features (sex, marriage and age are excluded)")

    print("3) Baseline: logistic regression")
    logit = fit_logistic(X_tr, y_tr)

    print("4) XGBoost with a small grid search + early stopping")
    xgb, grid = fit_xgboost(X_tr, y_tr, X_va, y_va)

    models = {"Logistic regression": logit, "XGBoost": xgb}
    val_scores = {n: m.predict_proba(X_va)[:, 1] for n, m in models.items()}
    test_scores = {n: m.predict_proba(X_te)[:, 1] for n, m in models.items()}

    print("5) Choose thresholds by expected cost on the VALIDATION set")
    thresholds = {n: evaluate.choose_threshold(y_va, s) for n, s in val_scores.items()}
    for n, t in thresholds.items():
        print(f"   {n}: threshold = {t:.2f}")

    print("6) Final evaluation on the TEST set (used once)")
    metrics = {n: evaluate.summarize(y_te, s, thresholds[n]) for n, s in test_scores.items()}
    # Reference point: approve everyone (no model at all)
    approve_all_cost = y_te.mean() * config.COST_FN
    for n, m in metrics.items():
        c = m["at_chosen_threshold"]
        print(f"   {n:20s} ROC-AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}  "
              f"Brier {m['brier']:.4f}  ECE {m['ece']:.3f} | at t={c['threshold']:.2f}: "
              f"recall {pct(c['recall'])}  precision {pct(c['precision'])}  "
              f"approve {pct(c['approval_rate'])}  cost {c['expected_cost_per_applicant']:.3f}")
    print(f"   approve-everyone cost = {approve_all_cost:.3f}")

    figures.roc_pr(y_te, test_scores, metrics)
    figures.calibration(y_te, test_scores)
    figures.cost(y_va, val_scores["XGBoost"], thresholds["XGBoost"])

    print("7) SHAP explanations")
    importance = explain.make_shap_figures(xgb, X_te)
    print("   top features:", ", ".join(importance.head(5).index))

    print("8) Fairness audit (test set)")
    audit = fairness.audit(test, test_scores["XGBoost"], thresholds["XGBoost"])
    figures.fairness(audit)
    for attr, res in audit.items():
        print(f"   {attr:9s} disparate impact {res['disparate_impact_ratio']:.2f}  "
              f"FPR gap {res['fpr_gap']:.3f}  TPR gap {res['tpr_gap']:.3f}")

    # --- Save everything -------------------------------------------------
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    test_feat_scores = test_scores["XGBoost"]
    # A small "application queue" for the app: real test-set clients spread
    # across the risk range (sorted from lowest to highest predicted risk).
    examples = {}
    for target in [0.03, 0.08, 0.13, 0.25, 0.45, 0.80]:
        i = int(np.argmin(np.abs(test_feat_scores - target)))
        examples[f"APP-{30417 + 37 * i}"] = test.iloc[i][config.RAW_INPUT_COLS].to_dict()
    bundle = {
        "model": xgb,
        "baseline": logit,
        "threshold": thresholds["XGBoost"],
        "features": MODEL_FEATURES,
        "raw_inputs": config.RAW_INPUT_COLS,
        "cost_fn": config.COST_FN,
        "cost_fp": config.COST_FP,
        "base_rate": float(y_tr.mean()),
        "test_metrics": metrics["XGBoost"],
        "train_medians": train[config.RAW_INPUT_COLS].median().to_dict(),
        "examples": {k: {c: float(v) for c, v in d.items()} for k, d in examples.items()},
        "versions": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                     "sklearn": sklearn.__version__},
    }
    joblib.dump(bundle, config.MODEL_BUNDLE, compress=3)

    out = {
        "data": {"n_total": len(df), "n_train": len(train), "n_val": len(val), "n_test": len(test),
                 "default_rate": float(df[config.TARGET].mean())},
        "eda": eda_summary,
        "costs": {"fn": config.COST_FN, "fp": config.COST_FP,
                  "theoretical_threshold": config.COST_FP / (config.COST_FP + config.COST_FN),
                  "approve_everyone_cost_per_applicant": float(approve_all_cost)},
        "thresholds": thresholds,
        "test_metrics": metrics,
        "xgb_grid": grid.to_dict(orient="records"),
        "shap_importance_top15": {k: float(v) for k, v in importance.head(15).items()},
        "fairness": audit,
    }
    config.METRICS_JSON.write_text(json.dumps(out, indent=2, default=float))
    print(f"Saved {config.MODEL_BUNDLE.relative_to(config.ROOT)} and "
          f"{config.METRICS_JSON.relative_to(config.ROOT)}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
