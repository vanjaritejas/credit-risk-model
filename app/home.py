"""RiskLens home: a simple credit card risk check for non-technical users.

Six plain questions -> Low / Medium / High risk, a one-sentence reason, what
helps and what hurts, and "what if" comparisons. Technical detail lives in
the optional "How it works" section. Design tokens: see DESIGN.md.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditrisk import config  # noqa: E402
from creditrisk.explain import contributions  # noqa: E402
from creditrisk.features import add_features  # noqa: E402
from creditrisk.simple import (  # noqa: E402
    HIGH_FROM, LAST_MONTH_OPTIONS, answers_to_row, friendly_factors, risk_band, what_ifs,
)


@st.cache_resource
def load_bundle():
    return joblib.load(config.MODEL_BUNDLE)


@st.cache_data
def load_metrics():
    return json.loads(config.METRICS_JSON.read_text()) if config.METRICS_JSON.exists() else None


bundle = load_bundle()
metrics = load_metrics()
model = bundle["model"]
MEDIUM_FROM = bundle["threshold"]
TEST = bundle["test_metrics"]
RECALL = TEST["at_chosen_threshold"]["recall"]


def score_row(row: dict) -> float:
    return float(model.predict_proba(add_features(pd.DataFrame([row]))[bundle["features"]])[:, 1][0])


# --------------------------------------------------------------------------
# Styles (tokens from DESIGN.md)
# --------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui import CHECK_ICON, DOWN, ICONS, UP, inject, show  # noqa: E402

inject()

# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
left, right = st.columns([11, 9], gap="large", vertical_alignment="center")
with left:
    show(f"""
<div class="rl rl-hero">
  <div class="rl-eyebrow">Credit card risk check</div>
  <h1>Will next month's card payment be missed?</h1>
  <p class="rl-lead">Answer six simple questions about a credit card account. RiskLens tells you if the risk
  is low, medium or high, and explains why in plain words.</p>
  <div class="rl-cta">
    <a class="rl-btn primary" href="#check" target="_self">Start the check</a>
    <a class="rl-btn secondary" href="#how" target="_self">How it works</a>
  </div>
  <div class="rl-trust">
    <span>{CHECK_ICON}Built on 30,000 real card accounts</span>
    <span>{CHECK_ICON}Takes about a minute</span>
    <span>{CHECK_ICON}No sign-up, answers are not saved</span>
  </div>
</div>""")
with right:
    show(f"""
<div class="rl rl-demo" role="img" aria-label="Animated example: choose how last month's bill was paid, RiskLens checks the history, and shows Low risk with the main reason.">
  <div class="rl-demo-top"><span>Quick check · example</span><span class="rl-dots"><i></i><i></i><i></i></span></div>
  <div class="rl-frame rl-f1">
    <div class="rl-q">Question 4 of 6</div>
    <div class="rl-qt">How was last month's bill paid?</div>
    <div class="rl-chip pick">Paid in full <span class="r"></span></div>
    <div class="rl-chip">Paid the minimum <span class="r"></span></div>
    <div class="rl-chip">1 month late <span class="r"></span></div>
    <div class="rl-chip">2+ months late <span class="r"></span></div>
  </div>
  <div class="rl-tap"></div>
  <div class="rl-frame rl-f2">
    <div class="rl-q">Step 2</div>
    <div class="rl-qt">Checking the account</div>
    <div class="rl-bar"><b></b></div>
    <div class="rl-checks">✓&nbsp; Payment history<br>✓&nbsp; Bill compared with the credit limit<br>✓&nbsp; How much of each bill is repaid</div>
  </div>
  <div class="rl-frame rl-f3">
    <span class="rl-res-chip low">{ICONS['low']} Low risk</span>
    <div class="rl-res-big">About 4 in 100</div>
    <div class="rl-res-txt">accounts like this miss next month's payment.</div>
    <div class="rl-meter"><span class="m1"></span><span class="m2"></span><span class="m3"></span><span class="mk" style="left:8%"></span></div>
    <div class="rl-meter-l"><div>Low</div><div>Medium</div><div>High</div></div>
    <div class="rl-reason" style="font-size:14px">Main reason: bills are paid in full and never late.</div>
  </div>
</div>""")

show("""
<div class="rl rl-steps">
  <div class="rl-step"><div class="rl-num">1</div><div><h3>Answer six questions</h3>
    <p>Credit limit, usual bill and payment, and how bills were paid recently.</p></div></div>
  <div class="rl-step"><div class="rl-num">2</div><div><h3>Get a clear result</h3>
    <p>Low, medium or high risk, shown as "about N in 100 similar accounts".</p></div></div>
  <div class="rl-step"><div class="rl-num">3</div><div><h3>See what drives it</h3>
    <p>What helps, what hurts, and how the result would change.</p></div></div>
</div>""")

# --------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------
show("""<div id="check" class="rl rl-section"><h2>Check an account</h2>
<p class="sub">Use typical numbers from the last six months. Amounts are in New Taiwan dollars (NT$),
because the model learned from a bank in Taiwan. NT$ 100,000 is about US$ 3,000.</p></div>""")

DEFAULTS = dict(limit=100_000, bill=40_000, paid=2_000, last_month="Paid the minimum", late_count=0, education=2)
if "answers" not in st.session_state:
    st.session_state.answers = DEFAULTS
    st.session_state.submitted = False

form_col, result_col = st.columns([1, 1], gap="large")
with form_col:
    with st.container(key="rlcard_form"):
        with st.form("check_form", border=False):
            a = st.session_state.answers
            limit = st.number_input("1. Credit limit on the card (NT$)", min_value=10_000, max_value=1_000_000,
                                    value=int(a["limit"]), step=10_000,
                                    help="The most the card holder is allowed to spend.")
            c1, c2 = st.columns(2)
            bill = c1.number_input("2. Monthly bill (NT$)", min_value=0, max_value=1_000_000,
                                   value=int(a["bill"]), step=1_000,
                                   help="The amount on a typical monthly statement in the last 6 months.")
            paid = c2.number_input("3. Monthly payment (NT$)", min_value=0, max_value=1_000_000,
                                   value=int(a["paid"]), step=1_000,
                                   help="How much is usually paid back each month in the last 6 months.")
            last_month = st.segmented_control(
                "4. How was last month's bill paid?", list(LAST_MONTH_OPTIONS), default=a["last_month"],
                help="'Paid the minimum' means only the smallest required amount was paid.")
            late_count = st.segmented_control(
                "5. In the last 6 months, how many payments were late?", list(range(7)), default=a["late_count"],
                format_func=lambda n: "None" if n == 0 else str(n),
                help="Count each month where the payment came after the due date.")
            education = st.selectbox("6. Highest education of the card holder", list(config.EDUCATION_LABELS),
                                     index=list(config.EDUCATION_LABELS).index(a["education"]),
                                     format_func=lambda k: config.EDUCATION_LABELS[k].capitalize(),
                                     help="The model uses this, but it has only a small effect.")
            go = st.form_submit_button("See the result", type="primary", use_container_width=True)
        if go:
            last_month = last_month or "Paid the minimum"
            late_count = int(late_count or 0)
            if LAST_MONTH_OPTIONS[last_month] >= 1:
                late_count = max(late_count, 1)   # a late last month counts as one late payment
            st.session_state.answers = dict(limit=limit, bill=bill, paid=paid, last_month=last_month,
                                            late_count=late_count, education=education)
            st.session_state.submitted = True
            st.rerun()

answers = st.session_state.answers
row = answers_to_row(**answers)
X = add_features(pd.DataFrame([row]))[bundle["features"]]
prob = float(model.predict_proba(X)[:, 1][0])
band = risk_band(prob, MEDIUM_FROM)
factors = friendly_factors(contributions(model, X).iloc[0].drop("bias"), X.iloc[0])
hurts = factors[factors > 0].sort_values(ascending=False).head(3)
helps = factors[factors < 0].sort_values().head(3)
alts = [w for w in what_ifs(answers, score_row) if w["p"] <= prob - 0.01]

REASON_NOUN = {"no late payments": "the late payments",
               "the full bill paid each month": "paying only part of each bill",
               "less than 30% of the limit used": "using a large part of the credit limit"}
n = round(prob * 100)
count_text = "Fewer than 1 in 100" if n < 1 else f"About {n} in 100"
if band != "Low" and alts:
    w = alts[0]
    reason = (f"Main reason: {REASON_NOUN[w['change']]}. With {w['change']}, the estimate would be "
              f"about {round(100 * w['p'])} in 100 ({risk_band(w['p'], MEDIUM_FROM).lower()} risk).")
elif band != "Low" and len(hurts):
    reason = f"Main reason: {hurts.index[0]}."
elif len(helps):
    reason = f"Main reason: {helps.index[0]}."
else:
    reason = "Nothing in this account stands out as unusually risky or safe."

# Meter marker: each band takes one third of the bar.
if band == "Low":
    pos = prob / MEDIUM_FROM / 3
elif band == "Medium":
    pos = 1 / 3 + (prob - MEDIUM_FROM) / (HIGH_FROM - MEDIUM_FROM) / 3
else:
    pos = 2 / 3 + min((prob - HIGH_FROM) / (1 - HIGH_FROM), 1) / 3
pos = min(max(pos, 0.01), 0.99)


def li(icon, text):
    return f"<div class='rl-li'>{icon}<span>{html.escape(text[0].upper() + text[1:])}</span></div>"


with result_col:
    with st.container(key="rlresult"):
        cls = band.lower()
        example = ("" if st.session_state.submitted else
                   "<div class='rl-example'>Example result. Change the answers and press "
                   "<b>See the result</b>.</div>")
        parts = [f"""<div class="rl">{example}
<span class="rl-res-chip {cls}">{ICONS[cls]} {band} risk</span>
<div class="rl-res-big" style="font-size:40px">{count_text}</div>
<div class="rl-res-txt" style="font-size:16px">accounts like this miss next month's payment
(the average is about {round(100 * bundle['base_rate'])} in 100).</div>
<div class="rl-meter"><span class="m1"></span><span class="m2"></span><span class="m3"></span>
<span class="mk" style="left:{100 * pos:.1f}%"></span></div>
<div class="rl-meter-l"><div>Low</div><div>Medium</div><div>High</div></div>
<div class="rl-reason">{html.escape(reason)}</div>
<div class="rl-list">"""]
        if len(hurts):
            parts.append("<h4>Raises the risk</h4>" + "".join(li(UP, t) for t in hurts.index))
        if len(helps):
            parts.append("<h4>Lowers the risk</h4>" + "".join(li(DOWN, t) for t in helps.index))
        if alts:
            parts.append("<h4>The estimate would change with</h4>" + "".join(
                f"<div class='rl-whatif'><span>{html.escape(w['change'].capitalize())}</span>"
                f"<b>{round(100 * w['p'])} in 100 · {risk_band(w['p'], MEDIUM_FROM)}</b></div>" for w in alts))
        parts.append("</div><div class='rl-note'>An estimate from a model trained on 2005 data. "
                     "It is not a credit decision and not financial advice.</div></div>")
        show("".join(parts))

# --------------------------------------------------------------------------
# How it works
# --------------------------------------------------------------------------
show(f"""
<div id="how" class="rl rl-section"><h2>How it works</h2>
<p class="sub">RiskLens learned from the real history of 30,000 credit card accounts at a bank in Taiwan
(2005). For each account it knows whether the next payment was missed.</p>
<div class="rl-how">
  <div><h3>It looks for patterns</h3><p>Accounts with recent late payments, bills close to the credit limit,
  or small repayments missed payments far more often. The model learned these patterns from the data.</p></div>
  <div><h3>It gives a probability</h3><p>"About 7 in 100" means that, of 100 past accounts like this one,
  about 7 missed the next payment. Below {round(100 * MEDIUM_FROM)} in 100 is low risk,
  {round(100 * MEDIUM_FROM)} to {round(100 * HIGH_FROM)} is medium, above {round(100 * HIGH_FROM)} is high.</p></div>
  <div><h3>It is checked for fairness</h3><p>The model never sees sex, marital status or age. We test its
  results across those groups anyway, because other answers can act as stand-ins.</p></div>
</div>
<div class="rl-stats">
  <div class="rl-stat"><div class="v">30,000</div><div class="l">real card accounts in the data</div></div>
  <div class="rl-stat"><div class="v">{round(100 * RECALL)}%</div><div class="l">of missed payments caught on test accounts</div></div>
  <div class="rl-stat"><div class="v">{TEST['roc_auc']:.2f}</div><div class="l">ranking score (ROC-AUC, 1.0 is perfect)</div></div>
  <div class="rl-stat"><div class="v">6,000</div><div class="l">accounts held back to test it fairly</div></div>
</div></div>""")

with st.expander("Technical details (for data people)"):
    st.markdown(
        "- **Data:** UCI *Default of Credit Card Clients* (Yeh & Lien, 2009), CC BY 4.0. 22% of accounts defaulted.\n"
        "- **Model:** XGBoost, compared with a logistic-regression scorecard. Split 60/20/20; the test set was used once.\n"
        f"- **Test results:** ROC-AUC {TEST['roc_auc']:.3f}, PR-AUC {TEST['pr_auc']:.3f}, Brier {TEST['brier']:.4f}.\n"
        f"- **Cut-off:** {MEDIUM_FROM:.2f}, chosen to minimise expected cost (a missed default costs 5× a lost good customer).\n"
        "- **Simple form:** the six answers are expanded into the model's 6-month history, assuming the bill and payment "
        "were similar each month. For month-by-month detail, use the underwriter console.\n"
        "- **Explanations:** SHAP values grouped into everyday topics, plus re-scored \"what if\" versions of the account.\n"
        "- **Limits:** one bank, one country, 2005 (distribution shift); no income or credit-bureau data."
    )
    c1, c2 = st.columns(2)
    for col, img in zip([c1, c2, c1, c2], ["roc_pr_curves.png", "calibration.png",
                                           "shap_importance_bar.png", "fairness_by_group.png"]):
        if (config.FIGURES_DIR / img).exists():
            col.image(str(config.FIGURES_DIR / img), use_container_width=True)
    st.page_link("console.py", label="Open the underwriter console (month-by-month view)",
                 icon=":material/arrow_forward:")

st.page_link("germany.py", label="Also try: the personal loan check, trained on a second market (Germany)",
             icon=":material/arrow_forward:")

show("""<div class="rl-foot">RiskLens is a portfolio demo by Tejas Vanjari, not a real lender. Data: UCI Machine
Learning Repository, “Default of Credit Card Clients” (CC BY 4.0). Estimates are not credit decisions or
financial advice. <a href="https://github.com/vanjaritejas/credit-risk-model/blob/main/docs/RiskLens_Report.pdf" target="_blank">Full report (PDF, plain language)</a> · <a href="https://github.com/vanjaritejas/credit-risk-model" target="_blank">Source code</a></div>""")
