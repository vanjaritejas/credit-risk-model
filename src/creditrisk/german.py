"""Second market: UCI Statlog German Credit (1,000 personal-loan applicants).

The codes in the raw file (A11, A34, ...) are turned into readable labels from
the official data dictionary (german.doc). Sex/marital status, age and
"foreign worker" are NOT model inputs; they are kept only for the bias audit,
the same rule we use for the Taiwan model.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config

RAW = config.ROOT / "data" / "raw" / "german.data"
BUNDLE = config.MODELS_DIR / "german_bundle.joblib"
METRICS_JSON = config.REPORTS_DIR / "german_metrics.json"
TARGET = "bad"

COLUMNS = [
    "checking", "duration_months", "credit_history", "purpose", "amount", "savings",
    "employment", "installment_rate", "personal_status_sex", "other_debtors",
    "residence_years", "property", "age", "other_plans", "housing", "existing_credits",
    "job", "dependents", "telephone", "foreign_worker", "label",
]

CODES = {
    "checking": {"A11": "below 0 DM", "A12": "0 to 200 DM", "A13": "200 DM or more",
                 "A14": "no checking account"},
    "credit_history": {"A30": "no credits taken / all paid back", "A31": "all credits at this bank paid back",
                       "A32": "existing credits paid back on time so far", "A33": "delays in paying in the past",
                       "A34": "critical account / credits at other banks"},
    "purpose": {"A40": "new car", "A41": "used car", "A42": "furniture / equipment", "A43": "radio / TV",
                "A44": "domestic appliances", "A45": "repairs", "A46": "education", "A47": "vacation",
                "A48": "retraining", "A49": "business", "A410": "other"},
    "savings": {"A61": "below 100 DM", "A62": "100 to 500 DM", "A63": "500 to 1,000 DM",
                "A64": "1,000 DM or more", "A65": "unknown / none"},
    "employment": {"A71": "unemployed", "A72": "less than 1 year", "A73": "1 to 4 years",
                   "A74": "4 to 7 years", "A75": "7 years or more"},
    "personal_status_sex": {"A91": "male: divorced/separated", "A92": "female: divorced/separated/married",
                            "A93": "male: single", "A94": "male: married/widowed", "A95": "female: single"},
    "other_debtors": {"A101": "none", "A102": "co-applicant", "A103": "guarantor"},
    "property": {"A121": "real estate", "A122": "savings agreement / life insurance",
                 "A123": "car or other", "A124": "unknown / none"},
    "other_plans": {"A141": "bank", "A142": "stores", "A143": "none"},
    "housing": {"A151": "rent", "A152": "own", "A153": "for free"},
    "job": {"A171": "unemployed / unskilled, non-resident", "A172": "unskilled, resident",
            "A173": "skilled employee / official", "A174": "management / self-employed / highly qualified"},
    "telephone": {"A191": "none", "A192": "yes"},
    "foreign_worker": {"A201": "yes", "A202": "no"},
}

SENSITIVE = ["personal_status_sex", "age", "foreign_worker"]
CATEGORICAL = ["checking", "credit_history", "purpose", "savings", "employment", "other_debtors",
               "property", "other_plans", "housing", "job", "telephone"]
NUMERIC = ["duration_months", "amount", "installment_rate", "residence_years", "existing_credits",
           "dependents", "amount_per_month"]
FEATURES = CATEGORICAL + NUMERIC
RAW_INPUTS = CATEGORICAL + [c for c in NUMERIC if c != "amount_per_month"]


def load() -> pd.DataFrame:
    if not RAW.exists():
        raise FileNotFoundError(f"{RAW} not found. Run `python scripts/download_german.py` first.")
    df = pd.read_csv(RAW, sep=r"\s+", header=None, names=COLUMNS)
    for col, mapping in CODES.items():
        df[col] = df[col].map(mapping)
    df[TARGET] = (df.pop("label") == 2).astype(int)    # 1 = good, 2 = bad in the raw file
    df["sex"] = df["personal_status_sex"].str.split(":").str[0]
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["amount_per_month"] = out["amount"] / out["duration_months"].clip(lower=1)
    return out


def split(df: pd.DataFrame, seed: int = config.SEED):
    return train_test_split(df, test_size=0.20, stratify=df[TARGET], random_state=seed)


def _preprocessor(scale: bool) -> ColumnTransformer:
    num = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("scale", StandardScaler())]) if scale else "passthrough"
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
         ("num", num, NUMERIC)],
        verbose_feature_names_out=False,
    )


def build_logistic() -> Pipeline:
    return Pipeline([("pre", _preprocessor(scale=True)),
                     ("clf", LogisticRegression(C=0.5, max_iter=3000))])


def build_xgb(**params) -> Pipeline:
    clf = XGBClassifier(learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                        random_state=config.SEED, n_jobs=-1, **params)
    return Pipeline([("pre", _preprocessor(scale=False)), ("clf", clf)])


def tune_xgb(X, y, verbose=True):
    """Pick depth / trees / min_child_weight by 5-fold CV log-loss on the training split."""
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    best, best_loss, rows = None, np.inf, []
    for depth, n, mcw in itertools.product([2, 3, 4], [150, 300, 600], [1, 5]):
        p = cross_val_predict(build_xgb(max_depth=depth, n_estimators=n, min_child_weight=mcw),
                              X, y, cv=cv, method="predict_proba")[:, 1]
        loss = log_loss(y, p)
        rows.append({"max_depth": depth, "n_estimators": n, "min_child_weight": mcw, "cv_logloss": loss})
        if loss < best_loss:
            best, best_loss = dict(max_depth=depth, n_estimators=n, min_child_weight=mcw), loss
    if verbose:
        print(f"    best xgb {best}  cv logloss={best_loss:.4f}")
    return best, pd.DataFrame(rows).sort_values("cv_logloss")


def oof_scores(model_factory, X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    return cross_val_predict(model_factory(), X, y, cv=cv, method="predict_proba")[:, 1]


def grouped_contributions(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP per ORIGINAL column (one-hot columns are summed back together)."""
    from xgboost import DMatrix

    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    Z = pre.transform(X)
    names = list(pre.get_feature_names_out())
    contrib = clf.get_booster().predict(DMatrix(np.asarray(Z, dtype=float)), pred_contribs=True)
    df = pd.DataFrame(contrib[:, :-1], columns=names, index=X.index)
    owner = {}
    for n in names:
        owner[n] = next((c for c in CATEGORICAL if n.startswith(c + "_")), n)
    return df.T.groupby(pd.Series(owner)).sum().T


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 24, 34, 49, 200], labels=["under 25", "25-34", "35-49", "50+"])


# --- plain language for the app ------------------------------------------
NATURAL = {
    "checking": {"below 0 DM": "an overdrawn checking account (below 0 DM)",
                 "0 to 200 DM": "a checking account with 0 to 200 DM",
                 "200 DM or more": "a checking account with 200 DM or more",
                 "no checking account": "no checking account at this bank"},
    "credit_history": {"no credits taken / all paid back": "no past credits, or all paid back",
                       "all credits at this bank paid back": "all credits at this bank paid back",
                       "existing credits paid back on time so far": "existing credits paid on time so far",
                       "delays in paying in the past": "payment delays in the past",
                       "critical account / credits at other banks": "a critical account or credits at other banks"},
    "other_debtors": {"none": "no co-applicant or guarantor", "co-applicant": "a co-applicant",
                      "guarantor": "a guarantor"},
    "property": {"real estate": "owns real estate", "savings agreement / life insurance":
                 "has a savings agreement or life insurance", "car or other": "owns a car or other property",
                 "unknown / none": "no known property"},
    "other_plans": {"none": "no other instalment plans", "bank": "other instalment plans at a bank",
                    "stores": "other instalment plans at stores"},
    "housing": {"rent": "rents their home", "own": "owns their home", "for free": "lives rent-free"},
    "telephone": {"yes": "a telephone in their own name", "none": "no telephone in their own name"},
}


def phrase(col: str, row: pd.Series) -> str:
    """Plain-language description of one answer, for the app."""
    v = row[col]
    if col in NATURAL:
        return NATURAL[col].get(v, f"{col.replace('_', ' ')}: {v}")
    return {
        "purpose": lambda: f"a loan for {v}",
        "savings": lambda: "no known savings" if v == "unknown / none" else f"savings of {v}",
        "employment": lambda: "currently unemployed" if v == "unemployed" else f"{v} in the current job",
        "job": lambda: f"job: {v}",
        "duration_months": lambda: f"a loan length of {int(v)} months",
        "amount": lambda: f"a loan of {v:,.0f} DM",
        "amount_per_month": lambda: f"about {v:,.0f} DM borrowed per month of the loan",
        "installment_rate": lambda: f"instalments that take a {['', 'small', 'medium', 'large', 'very large'][int(v)]} share of income",
        "residence_years": lambda: f"{int(v)} year(s) at the current address",
        "existing_credits": lambda: f"{int(v)} existing credit(s) at this bank",
        "dependents": lambda: f"{int(v)} dependent(s)",
    }.get(col, lambda: col)()
