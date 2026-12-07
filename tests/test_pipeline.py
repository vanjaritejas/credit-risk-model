import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditrisk import config, data, evaluate  # noqa: E402
from creditrisk.features import ENGINEERED_COLS, MODEL_FEATURES, add_features  # noqa: E402


def one_applicant(**overrides):
    row = {c: 0 for c in config.RAW_INPUT_COLS}
    row.update(LIMIT_BAL=100_000, EDUCATION=2)
    row.update({f"BILL_AMT{i}": 50_000 for i in range(1, 7)})
    row.update({f"PAY_AMT{i}": 5_000 for i in range(1, 7)})
    row.update(overrides)
    return pd.DataFrame([row])


def test_features_single_row():
    out = add_features(one_applicant(PAY_1=2, PAY_2=1, PAY_3=-1))
    assert set(MODEL_FEATURES) <= set(out.columns)
    r = out.iloc[0]
    assert r["months_late_count"] == 2
    assert r["max_months_late"] == 2
    assert r["months_paid_full"] == 1
    assert r["util_recent"] == pytest.approx(0.5)
    assert r["pay_to_bill_ratio_6m"] == pytest.approx(0.1)
    assert not out[ENGINEERED_COLS].isna().any().any()


def test_features_handle_zero_and_negative_bills():
    df = one_applicant(**{f"BILL_AMT{i}": -100 for i in range(1, 7)})
    r = add_features(df).iloc[0]
    assert r["pay_to_bill_ratio_6m"] == 1.0   # nothing owed -> treated as fully repaid
    assert np.isfinite(r[ENGINEERED_COLS].astype(float)).all()


def test_clean_merges_undocumented_codes():
    df = pd.DataFrame({"ID": [1, 2, 3], "PAY_0": [0, 0, 0],
                       "EDUCATION": [0, 5, 2], "MARRIAGE": [0, 1, 2]})
    out = data.clean(df)
    assert "PAY_1" in out and "ID" not in out
    assert out["EDUCATION"].tolist() == [4, 4, 2]
    assert out["MARRIAGE"].tolist() == [3, 1, 2]


def test_threshold_follows_costs():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20_000)
    y = (rng.uniform(0, 1, p.size) < p).astype(int)   # perfectly calibrated scores
    t = evaluate.choose_threshold(y, p, cost_fn=5, cost_fp=1)
    assert t == pytest.approx(1 / 6, abs=0.03)
    t_equal = evaluate.choose_threshold(y, p, cost_fn=1, cost_fp=1)
    assert t_equal == pytest.approx(0.5, abs=0.05)


@pytest.mark.skipif(not config.MODEL_BUNDLE.exists(), reason="run scripts/train.py first")
def test_bundle_scores_examples_in_order():
    import joblib
    b = joblib.load(config.MODEL_BUNDLE)
    X = add_features(pd.DataFrame(list(b["examples"].values())))[b["features"]]
    p = b["model"].predict_proba(X)[:, 1]
    assert all(a < b for a, b in zip(p, p[1:]))   # queue is sorted by risk
