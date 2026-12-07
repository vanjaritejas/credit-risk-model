"""The two models we compare.

1. Logistic regression: the industry baseline. Credit scorecards at banks
   have used it for decades because it is simple and easy to explain to
   regulators.
2. XGBoost: gradient-boosted trees. It usually finds non-linear patterns
   (for example "late payments matter much more when utilisation is high").

Neither model uses class weights. We want the predicted probabilities to stay
CALIBRATED (a score of 0.30 should mean about a 30% chance of default), and we
handle the class imbalance with the decision threshold instead (evaluate.py).
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config
from .features import MODEL_FEATURES, MONEY_COLS


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_logistic() -> Pipeline:
    other_cols = [c for c in MODEL_FEATURES if c not in MONEY_COLS + ["EDUCATION"]]
    pre = ColumnTransformer(
        [
            ("money", Pipeline([
                ("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), MONEY_COLS),
            ("edu", OneHotEncoder(handle_unknown="ignore"), ["EDUCATION"]),
            ("num", StandardScaler(), other_cols),
        ]
    )
    return Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(C=1.0, max_iter=2000)),
    ])


def fit_logistic(X_train: pd.DataFrame, y_train) -> Pipeline:
    model = build_logistic()
    model.fit(X_train, y_train)
    return model


def fit_xgboost(X_train, y_train, X_val, y_val, seed: int = config.SEED, verbose: bool = True):
    """Small grid search. Each setting uses early stopping on the validation set.

    Returns the best model (lowest validation log-loss) and a table of results.
    """
    grid = {
        "max_depth": [3, 4, 5],
        "min_child_weight": [1, 10],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    }
    keys = list(grid)
    results, best, best_loss = [], None, np.inf
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        model = XGBClassifier(
            n_estimators=2000,
            learning_rate=0.03,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            early_stopping_rounds=100,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            **params,
        )
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        loss = log_loss(y_val, model.predict_proba(X_val)[:, 1])
        results.append({**params, "best_iteration": int(model.best_iteration), "val_logloss": loss})
        if verbose:
            print(f"    xgb {params} -> trees={model.best_iteration}, val logloss={loss:.4f}")
        if loss < best_loss:
            best, best_loss = model, loss
    return best, pd.DataFrame(results).sort_values("val_logloss")
