"""RiskLens · personal loan check, trained on German bank data (UCI Statlog German Credit)."""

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from creditrisk import config  # noqa: E402
from creditrisk import german as G  # noqa: E402
from ui import DOWN, ICONS, UP, inject, show  # noqa: E402

inject()


@st.cache_resource
def load_bundle():
    return joblib.load(G.BUNDLE)


@st.cache_data
def load_metrics():
    return json.loads(G.METRICS_JSON.read_text()) if G.METRICS_JSON.exists() else None


B = load_bundle()
M = load_metrics()
MODEL = B["model"]
LOW_BELOW = B["threshold"]
HIGH_FROM = 0.50
TEST = B["test_metrics"]


def band_of(p: float) -> str:
    return "Low" if p < LOW_BELOW else ("Medium" if p < HIGH_FROM else "High")


def score(ans: dict) -> float:
    X = G.add_features(pd.DataFrame([ans]))[G.FEATURES]
    return float(MODEL.predict_proba(X)[:, 1][0])


show("""
<div class="rl rl-hero">
  <div class="rl-eyebrow">Personal loan risk check · Germany</div>
  <h1 style="font-size:44px; max-width:18ch">Is this personal loan likely to go bad?</h1>
  <p class="rl-lead">A second RiskLens model, trained on 1,000 personal-loan applicants from a German bank.
  Describe the loan and the applicant, and see if the risk is low, medium or high, and why.</p>
</div>""")

opts = {c: list(G.CODES[c].values()) for c in G.CATEGORICAL}
opts["purpose"] = [p for p in opts["purpose"] if p != "vacation"]   # never appears in the data
if "de_answers" not in st.session_state:
    st.session_state.de_answers = dict(B["defaults"])
    st.session_state.de_submitted = False
a = st.session_state.de_answers

form_col, result_col = st.columns([1, 1], gap="large")
with form_col:
    with st.container(key="rlcard_de_form"):
        with st.form("de_form", border=False):
            c1, c2 = st.columns(2)
            amount = c1.number_input("1. Loan amount (DM)", 250, 20_000, int(a["amount"]), 250,
                                     help="Amounts are in Deutsche Mark (DM), the currency in the data.")
            duration = c2.number_input("2. Loan length (months)", 4, 72, int(a["duration_months"]), 1)
            purpose = st.selectbox("3. What is the loan for?", opts["purpose"],
                                   index=opts["purpose"].index(a["purpose"]))
            checking = st.selectbox("4. Balance in the checking account", opts["checking"],
                                    index=opts["checking"].index(a["checking"]),
                                    help="The current account at this bank.")
            history = st.selectbox("5. Past credit history", opts["credit_history"],
                                   index=opts["credit_history"].index(a["credit_history"]),
                                   help="'Critical account' means problems on an account, "
                                        "or other loans at other banks.")
            savings = st.selectbox("6. Savings", opts["savings"], index=opts["savings"].index(a["savings"]))
            employment = st.selectbox("7. Time in current job", opts["employment"],
                                      index=opts["employment"].index(a["employment"]))
            housing = st.segmented_control("8. Housing", opts["housing"], default=a["housing"])
            with st.expander("More details (optional)"):
                d1, d2 = st.columns(2)
                rate = d1.select_slider("Instalment as share of income", [1, 2, 3, 4], int(a["installment_rate"]),
                                        format_func=lambda v: {1: "Small", 2: "Medium", 3: "Large", 4: "Very large"}[v],
                                        help="In the data: 1 = smallest share of disposable income, 4 = largest.")
                debtors = d2.selectbox("Co-applicant or guarantor", opts["other_debtors"],
                                       index=opts["other_debtors"].index(a["other_debtors"]))
                prop = d1.selectbox("Property", opts["property"], index=opts["property"].index(a["property"]))
                plans = d2.selectbox("Other instalment plans", opts["other_plans"],
                                     index=opts["other_plans"].index(a["other_plans"]))
                job = st.selectbox("Job", opts["job"], index=opts["job"].index(a["job"]))
                e1, e2, e3 = st.columns(3)
                credits = e1.number_input("Credits at this bank", 1, 4, int(a["existing_credits"]))
                dependents = e2.number_input("Dependents", 1, 2, int(a["dependents"]))
                residence = e3.number_input("Years at address", 1, 4, int(a["residence_years"]))
                phone = st.segmented_control("Telephone in own name", opts["telephone"], default=a["telephone"])
            go = st.form_submit_button("See the result", type="primary", use_container_width=True)
        if go:
            st.session_state.de_answers = dict(
                amount=float(amount), duration_months=float(duration), purpose=purpose, checking=checking,
                credit_history=history, savings=savings, employment=employment,
                housing=housing or a["housing"], installment_rate=float(rate), other_debtors=debtors,
                property=prop, other_plans=plans, job=job, existing_credits=float(credits),
                dependents=float(dependents), residence_years=float(residence), telephone=phone or a["telephone"])
            st.session_state.de_submitted = True
            st.rerun()

ans = st.session_state.de_answers
X = G.add_features(pd.DataFrame([ans]))[G.FEATURES]
prob = float(MODEL.predict_proba(X)[:, 1][0])
band = band_of(prob)
contrib = G.grouped_contributions(MODEL, X).iloc[0]
# amount and amount-per-month describe the same thing for a person: merge them.
contrib["amount"] = contrib.get("amount", 0) + contrib.pop("amount_per_month")
phr = pd.Series({G.phrase(c, X.iloc[0]): v for c, v in contrib.items() if abs(v) >= 0.05})
hurts = phr[phr > 0].sort_values(ascending=False).head(3)
helps = phr[phr < 0].sort_values().head(3)

alts = []
if ans["duration_months"] > 12:
    alts.append(("a loan half as long", {**ans, "duration_months": max(6.0, round(ans["duration_months"] / 2))}))
if ans["amount"] > 1_000:
    alts.append(("a loan half the size", {**ans, "amount": round(ans["amount"] / 2, -1)}))
if ans["other_debtors"] == "none":
    alts.append(("a guarantor", {**ans, "other_debtors": "guarantor"}))
alts = sorted(({"change": n, "p": score(alt)} for n, alt in alts), key=lambda w: w["p"])
alts = [w for w in alts if w["p"] <= prob - 0.01]

n = round(prob * 100)
count = "Fewer than 1 in 100" if n < 1 else f"About {n} in 100"
if band != "Low" and len(hurts):
    reason = f"Main reason: {hurts.index[0]}."
elif len(helps):
    reason = f"Main reason: {helps.index[0]}."
else:
    reason = "Nothing in this application stands out as unusually risky or safe."
if band != "Low" and alts:
    reason += f" With {alts[0]['change']}, the estimate would be about {round(100 * alts[0]['p'])} in 100."

if band == "Low":
    pos = prob / LOW_BELOW / 3
elif band == "Medium":
    pos = 1 / 3 + (prob - LOW_BELOW) / (HIGH_FROM - LOW_BELOW) / 3
else:
    pos = 2 / 3 + (prob - HIGH_FROM) / (1 - HIGH_FROM) / 3
pos = min(max(pos, 0.01), 0.99)


def li(icon, text):
    return f"<div class='rl-li'>{icon}<span>{html.escape(text[0].upper() + text[1:])}</span></div>"


with result_col:
    with st.container(key="rlresult_de"):
        cls = band.lower()
        example = ("" if st.session_state.de_submitted else
                   "<div class='rl-example'>Example: a typical application. Change the answers and press "
                   "<b>See the result</b>.</div>")
        parts = [f"""<div class="rl">{example}
<span class="rl-res-chip {cls}">{ICONS[cls]} {band} risk</span>
<div class="rl-res-big" style="font-size:40px">{count}</div>
<div class="rl-res-txt" style="font-size:16px">loans like this were classed as a bad credit risk by the bank
(the average is {round(100 * B['base_rate'])} in 100).</div>
<div class="rl-meter"><span class="m1"></span><span class="m2"></span><span class="m3"></span>
<span class="mk" style="left:{100 * pos:.1f}%"></span></div>
<div class="rl-meter-l"><div>Low</div><div>Medium</div><div>High</div></div>
<div class="rl-reason">{html.escape(reason)}</div><div class="rl-list">"""]
        if len(hurts):
            parts.append("<h4>Raises the risk</h4>" + "".join(li(UP, t) for t in hurts.index))
        if len(helps):
            parts.append("<h4>Lowers the risk</h4>" + "".join(li(DOWN, t) for t in helps.index))
        if alts:
            parts.append("<h4>The estimate would change with</h4>" + "".join(
                f"<div class='rl-whatif'><span>{html.escape(w['change'].capitalize())}</span>"
                f"<b>{round(100 * w['p'])} in 100 · {band_of(w['p'])}</b></div>" for w in alts))
        parts.append("</div><div class='rl-note'>An estimate from a model trained on old German bank data. "
                     "It is not a credit decision and not financial advice.</div></div>")
        show("".join(parts))

# --------------------------------------------------------------------------
c = TEST["at_chosen_threshold"]
fair = M["fairness"] if M else {}
age = {r["group"]: r for r in fair.get("age_band", {}).get("table", [])}
show(f"""
<div class="rl rl-section"><h2>About this model</h2>
<p class="sub">The data: 1,000 personal-loan applicants from a German bank, each labelled by the bank as a
good or bad credit risk. Prof. Hans Hofmann (University of Hamburg) donated it to the UCI repository in 1994.
It is small and old, so treat the results as a demo of the method, not of today's lending.</p>
<div class="rl-stats">
  <div class="rl-stat"><div class="v">1,000</div><div class="l">loan applicants in the data</div></div>
  <div class="rl-stat"><div class="v">{round(100 * c['recall'])}%</div><div class="l">of bad loans caught on 200 test applicants</div></div>
  <div class="rl-stat"><div class="v">{TEST['roc_auc']:.2f}</div><div class="l">ranking score (ROC-AUC, 1.0 is perfect)</div></div>
  <div class="rl-stat"><div class="v">{round(100 * c['approval_rate'])}%</div><div class="l">of test applicants approved at the 5:1 cost rule</div></div>
</div>
<div class="rl-how" style="margin-bottom:28px">
  <div><h3>Same rules as the card model</h3><p>Sex, marital status, age and "foreign worker" are not used as
  inputs. The cut-off follows the dataset's own cost rule: approving a bad loan costs 5 times more than
  turning down a good one.</p></div>
  <div><h3>An honest fairness result</h3><p>Applicants under 25 were approved much less often
  ({round(100 * age.get('under 25', {}).get('approval_rate', 0))}% vs
  {round(100 * age.get('35-49', {}).get('approval_rate', 0))}% for ages 35–49). Part of this is real (they
  defaulted more), but good young payers were also turned down more often. The test group is small (39 people).</p></div>
  <div><h3>Why so few approvals?</h3><p>30 in 100 loans in this data went bad, and missing one costs 5 times more.
  So the model only approves clearly safe loans. A bank with a different cost rule would approve more.</p></div>
</div></div>""")

with st.expander("Technical details (for data people)"):
    st.markdown(
        "- **Data:** UCI *Statlog (German Credit Data)*, CC BY 4.0. 30% bad credit risks.\n"
        "- **Method:** 80/20 stratified split. On the 800 training applicants, 5-fold cross-validation tuned "
        f"XGBoost ({', '.join(f'{k}={v}' for k, v in M['xgb_params'].items()) if M else ''}) and chose the "
        "cost-based cut-off from out-of-fold predictions. The 200 test applicants were used once.\n"
        f"- **Test results (XGBoost):** ROC-AUC {TEST['roc_auc']:.3f} (95% CI {TEST['roc_auc_95ci'][0]:.2f}–"
        f"{TEST['roc_auc_95ci'][1]:.2f}), PR-AUC {TEST['pr_auc']:.3f}, cut-off {LOW_BELOW:.2f}. "
        "Logistic regression: ROC-AUC "
        f"{M['test_metrics']['Logistic regression']['roc_auc']:.3f}.\n" if M else "")
    imgs = ["german_roc_pr_curves.png", "german_calibration.png", "german_shap_importance_bar.png",
            "german_fairness_by_group.png"]
    c1, c2 = st.columns(2)
    for col, img in zip([c1, c2, c1, c2], imgs):
        if (config.FIGURES_DIR / img).exists():
            col.image(str(config.FIGURES_DIR / img), use_container_width=True)

show("""<div class="rl-foot">RiskLens is a portfolio demo, not a real lender. Data: UCI Machine Learning Repository,
“Statlog (German Credit Data)”, Hofmann (1994), CC BY 4.0. Estimates are not credit decisions or financial advice.
<a href="https://github.com/vanjaritejas/credit-risk-model/blob/main/docs/RiskLens_Report.pdf" target="_blank">Full report (PDF, plain language)</a> · <a href="https://github.com/vanjaritejas/credit-risk-model" target="_blank">Source code</a></div>""")
