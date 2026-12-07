"""Second market: train and evaluate the German personal-loan model.

Usage:
    python scripts/download_german.py   # once
    python scripts/train_german.py

Method (the data is small, 1,000 applicants):
* 80/20 stratified split. The 200-applicant test set is used once, at the end.
* On the 800 training applicants: 5-fold cross-validation to tune XGBoost and to
  choose each model's cost-based threshold from out-of-fold predictions.
* Costs come from the dataset's own cost matrix: calling a bad customer good
  costs 5, calling a good customer bad costs 1.

Outputs: models/german_bundle.joblib, reports/german_metrics.json,
reports/figures/german_*.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditrisk import config, evaluate, figures, fairness  # noqa: E402
from creditrisk import german as G  # noqa: E402
from creditrisk.plotting import ORANGE, apply_style, save  # noqa: E402


def audit(df_test, scores, threshold):
    y = df_test[G.TARGET].to_numpy()
    attrs = {"sex": df_test["sex"], "age_band": G.age_band(df_test["age"]),
             "foreign_worker": df_test["foreign_worker"].map({"yes": "foreign worker", "no": "not foreign"})}
    out = {}
    for name, groups in attrs.items():
        tbl = fairness.group_table(y, scores, groups.reset_index(drop=True), threshold)
        out[name] = {
            "table": tbl.to_dict(orient="records"),
            "disparate_impact_ratio": float(tbl["approval_rate"].min() / tbl["approval_rate"].max()),
            "fpr_gap": float(tbl["fpr"].max() - tbl["fpr"].min()),
            "tpr_gap": float(tbl["tpr"].max() - tbl["tpr"].min()),
            "calibration_gap": float((tbl["mean_predicted_risk"] - tbl["actual_default_rate"]).abs().max()),
        }
    return out


def main() -> int:
    t0 = time.time()
    df = G.add_features(G.load())
    train, test = G.split(df)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    X_tr, y_tr = train[G.FEATURES], train[G.TARGET].to_numpy()
    X_te, y_te = test[G.FEATURES], test[G.TARGET].to_numpy()
    print(f"1) German credit: {len(df)} applicants, bad rate {df[G.TARGET].mean():.2f} "
          f"(train {len(train)}, test {len(test)})")

    print("2) Tune XGBoost with 5-fold CV on the training split")
    best, grid = G.tune_xgb(X_tr, y_tr)

    factories = {"Logistic regression": G.build_logistic, "XGBoost": lambda: G.build_xgb(**best)}
    print("3) Thresholds from out-of-fold predictions (cost FN=5, FP=1)")
    thresholds, models, test_scores = {}, {}, {}
    for name, make in factories.items():
        oof = G.oof_scores(make, X_tr, y_tr)
        thresholds[name] = evaluate.choose_threshold(y_tr, oof)
        models[name] = make().fit(X_tr, y_tr)
        test_scores[name] = models[name].predict_proba(X_te)[:, 1]
        print(f"   {name}: threshold {thresholds[name]:.2f}  (OOF ROC-AUC {roc_auc_score(y_tr, oof):.3f})")

    print("4) Test set (200 applicants, used once)")
    metrics = {n: evaluate.summarize(y_te, s, thresholds[n]) for n, s in test_scores.items()}
    for n, m in metrics.items():
        c = m["at_chosen_threshold"]
        print(f"   {n:20s} ROC-AUC {m['roc_auc']:.3f} [{m['roc_auc_95ci'][0]:.3f}-{m['roc_auc_95ci'][1]:.3f}]  "
              f"PR-AUC {m['pr_auc']:.3f}  Brier {m['brier']:.3f} | t={c['threshold']:.2f} recall {c['recall']:.0%} "
              f"precision {c['precision']:.0%} approve {c['approval_rate']:.0%} cost {c['expected_cost_per_applicant']:.3f}")
    approve_all = y_te.mean() * config.COST_FN
    print(f"   approve-everyone cost = {approve_all:.3f}")

    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    stability = {n: cross_val_score(f(), df[G.FEATURES], df[G.TARGET], cv=cv, scoring="roc_auc").tolist()
                 for n, f in factories.items()}
    for n, v in stability.items():
        print(f"   5-fold CV ROC-AUC on all 1,000, {n}: {np.mean(v):.3f} ± {np.std(v):.3f}")

    figures.roc_pr(y_te, test_scores, metrics, filename="german_roc_pr_curves.png")
    figures.calibration(y_te, test_scores, filename="german_calibration.png", n_bins=5)

    print("5) SHAP (grouped back to the original questions)")
    xgb = models["XGBoost"]
    contrib = G.grouped_contributions(xgb, X_te)
    imp = contrib.abs().mean().sort_values(ascending=False)
    apply_style()
    top = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh([c.replace("_", " ") for c in top.index], top.values, color=ORANGE, edgecolor="white",
            linewidth=2, height=0.7)
    ax.set_xlabel("mean |SHAP value| (impact on log-odds of a bad loan)")
    ax.set_title("What drives the German loan risk score")
    ax.grid(axis="y", visible=False)
    save(fig, config.FIGURES_DIR / "german_shap_importance_bar.png")
    print("   top:", ", ".join(imp.head(5).index))

    print("6) Fairness audit (test set)")
    fair = audit(test, test_scores["XGBoost"], thresholds["XGBoost"])
    figures.fairness(fair, filename="german_fairness_by_group.png")
    for a, r in fair.items():
        print(f"   {a:15s} DI {r['disparate_impact_ratio']:.2f}  FPR gap {r['fpr_gap']:.3f}  "
              f"groups {[(t['group'], t['n']) for t in r['table']]}")

    s = test_scores["XGBoost"]
    examples = {}
    for label, target in [("Example A", 0.05), ("Example B", 0.30), ("Example C", 0.75)]:
        i = int(np.argmin(np.abs(s - target)))
        examples[label] = test.iloc[i][G.RAW_INPUTS].to_dict()
    bundle = {
        "model": xgb, "threshold": thresholds["XGBoost"], "base_rate": float(y_tr.mean()),
        "test_metrics": metrics["XGBoost"], "features": G.FEATURES, "raw_inputs": G.RAW_INPUTS,
        "defaults": {c: (train[c].mode()[0] if c in G.CATEGORICAL else float(train[c].median()))
                     for c in G.RAW_INPUTS},
        "options": {c: sorted(df[c].unique().tolist()) for c in G.CATEGORICAL},
        "examples": examples,
    }
    joblib.dump(bundle, G.BUNDLE, compress=3)
    out = {
        "data": {"n_total": len(df), "n_train": len(train), "n_test": len(test),
                 "bad_rate": float(df[G.TARGET].mean())},
        "costs": {"fn": config.COST_FN, "fp": config.COST_FP,
                  "approve_everyone_cost_per_applicant": float(approve_all)},
        "xgb_params": best, "thresholds": thresholds, "test_metrics": metrics,
        "cv_roc_auc_all_data": stability, "xgb_grid": grid.to_dict(orient="records"),
        "shap_importance": {k: float(v) for k, v in imp.items()}, "fairness": fair,
    }
    G.METRICS_JSON.write_text(json.dumps(out, indent=2, default=float))
    print(f"Saved {G.BUNDLE.relative_to(config.ROOT)} and {G.METRICS_JSON.relative_to(config.ROOT)} "
          f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
