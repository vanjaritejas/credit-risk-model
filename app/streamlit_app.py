"""Score one credit card applicant with the trained XGBoost model.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditrisk import config  # noqa: E402
from creditrisk.explain import FEATURE_DESCRIPTIONS, contributions  # noqa: E402
from creditrisk.features import add_features  # noqa: E402

st.set_page_config(page_title="Credit Default Risk", page_icon="💳", layout="wide")

PAY_STATUS = {
    -2: "No credit used",
    -1: "Paid in full",
    0: "Paid minimum",
    1: "1 month late",
    2: "2 months late",
    3: "3 months late",
    4: "4 months late",
    5: "5 months late",
    6: "6 months late",
    7: "7 months late",
    8: "8+ months late",
}
RAISE = "#ec4647"   # pushes risk up
LOWER = "#257de0"   # pushes risk down


@st.cache_resource
def load_bundle():
    path = config.MODEL_BUNDLE
    if not path.exists():
        st.error("Model not found. Run `python scripts/train.py` first.")
        st.stop()
    return joblib.load(path)


bundle = load_bundle()
model = bundle["model"]
examples = bundle["examples"]


def set_example():
    name = st.session_state["example"]
    values = examples.get(name, bundle["train_medians"])
    for col, v in values.items():
        st.session_state[col] = int(round(v))


if "LIMIT_BAL" not in st.session_state:
    st.session_state["example"] = "Medium-risk example"
    set_example()

# --- Header ----------------------------------------------------------------
st.title("💳 Credit Card Default Risk")
st.caption(
    "Estimates the chance that a credit card client will **miss next month's payment**, "
    "using an XGBoost model trained on 30,000 real (anonymised) clients from Taiwan "
    "(UCI dataset, 2005). Educational demo only: not a real credit decision."
)

with st.sidebar:
    st.header("Applicant")
    st.selectbox("Load an example from the test set", list(examples) + ["Typical client (medians)"],
                 key="example", on_change=set_example)
    st.number_input("Credit limit (NT$)", min_value=10_000, max_value=1_000_000, step=10_000,
                    key="LIMIT_BAL")
    st.selectbox("Education", options=list(config.EDUCATION_LABELS),
                 format_func=lambda k: config.EDUCATION_LABELS[k], key="EDUCATION")
    st.info("Sex, marital status and age are **not** asked. The model does not use them "
            "(fair-lending rules). We only use them offline to audit for bias.", icon="⚖️")

    with st.expander("Business costs (sets the decision threshold)"):
        ratio = st.slider(
            "A missed default costs how many times more than rejecting a good customer?",
            min_value=1.0, max_value=15.0, value=float(bundle["cost_fn"] / bundle["cost_fp"]), step=0.5,
        )
        default_ratio = bundle["cost_fn"] / bundle["cost_fp"]
        threshold = bundle["threshold"] if ratio == default_ratio else 1.0 / (1.0 + ratio)
        st.caption(
            f"Threshold = **{threshold:.2f}**. At the default 5:1 we use the threshold tuned on "
            "validation data; otherwise we use the theory value 1 / (1 + ratio), which holds "
            "because the model is well calibrated."
        )

st.subheader("Last 6 months of account history")
st.caption("Month 1 = most recent. Amounts in New Taiwan dollars (NT$).")
cols = st.columns(3) + st.columns(3)
for i, c in enumerate(cols, start=1):
    with c.container(border=True):
        st.markdown(f"**Month {i}**")
        st.selectbox("Repayment status", options=list(PAY_STATUS), format_func=PAY_STATUS.get,
                     key=f"PAY_{i}")
        st.number_input("Bill amount", min_value=-500_000, max_value=2_000_000, step=1_000,
                        key=f"BILL_AMT{i}")
        st.number_input("Amount paid", min_value=0, max_value=2_000_000, step=1_000,
                        key=f"PAY_AMT{i}")

# --- Score -----------------------------------------------------------------
raw = pd.DataFrame([{c: st.session_state[c] for c in bundle["raw_inputs"]}])
X = add_features(raw)[bundle["features"]]
prob = float(model.predict_proba(X)[:, 1][0])
reject = prob >= threshold

st.divider()
left, right = st.columns([2, 3])
with left:
    st.subheader("Result")
    st.metric("Probability of default next month", f"{prob:.1%}",
              delta=f"{100 * (prob - bundle['base_rate']):+.1f} pts vs average client ({bundle['base_rate']:.0%})",
              delta_color="inverse")
    if reject:
        st.error(f"**High risk: review / decline.** Risk {prob:.1%} ≥ threshold {threshold:.1%}.", icon="⛔")
    else:
        st.success(f"**Low risk: approve.** Risk {prob:.1%} < threshold {threshold:.1%}.", icon="✅")
    m = bundle["test_metrics"]["at_chosen_threshold"]
    st.caption(
        f"On held-out test data at threshold {m['threshold']:.2f}, this rule catches "
        f"{m['recall']:.0%} of defaulters. {m['precision']:.0%} of declined clients really "
        f"default, and {m['approval_rate']:.0%} of clients are approved. "
        f"Test ROC-AUC {bundle['test_metrics']['roc_auc']:.3f}."
    )

with right:
    st.subheader("Why? Main reasons (SHAP)")
    contrib = contributions(model, X).iloc[0].drop("bias")
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
    chart_df = pd.DataFrame({
        "feature": [FEATURE_DESCRIPTIONS.get(f, f) for f in top.index],
        "value": [X.iloc[0][f] for f in top.index],
        "impact": top.values,
        "direction": ["raises risk" if v > 0 else "lowers risk" for v in top.values],
    })
    chart_df["value"] = chart_df["value"].map(lambda v: f"{v:,.2f}" if abs(v) < 10 else f"{v:,.0f}")
    chart = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4, height=18)
        .encode(
            x=alt.X("impact:Q", title="impact on risk (log-odds; right = riskier)"),
            y=alt.Y("feature:N", sort=list(chart_df["feature"]), title=None, axis=alt.Axis(labelLimit=320, labelOverlap=False, labelFontSize=12)),
            color=alt.Color("direction:N", title=None,
                            scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[RAISE, LOWER]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("feature:N", title="Feature"),
                     alt.Tooltip("value:N", title="Applicant value"),
                     alt.Tooltip("impact:Q", title="Impact (log-odds)", format="+.3f"),
                     alt.Tooltip("direction:N", title="Effect")],
        )
        .properties(height=alt.Step(34))
    )
    st.altair_chart(chart, use_container_width=True)
    ups = [FEATURE_DESCRIPTIONS.get(f, f) for f, v in top.items() if v > 0][:3]
    if reject and ups:
        st.markdown("**Top reasons for the decision:** " + "; ".join(ups) + ".")

with st.expander("How this model was built"):
    st.markdown(
        "- **Data:** UCI *Default of Credit Card Clients* (Yeh & Lien, 2009), CC BY 4.0. 22% of clients defaulted.\n"
        "- **Models:** logistic regression baseline vs XGBoost. XGBoost won on ROC-AUC, PR-AUC and calibration.\n"
        "- **Threshold:** chosen to minimise expected cost, not fixed at 0.5.\n"
        "- **Explanations:** exact TreeSHAP values for this applicant.\n"
        "- **Fairness:** audited approval and false-rejection rates by sex, marital status and age.\n"
        "- **Limits:** data from one Taiwanese bank in 2005; behaviour-based (needs 6 months of history); "
        "not validated for real lending."
    )
