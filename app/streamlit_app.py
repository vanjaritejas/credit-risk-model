"""RiskLens: a demo credit card underwriting console.

Scores one cardholder with the trained XGBoost model, assigns a risk grade,
recommends approve / refer / decline, and explains the decision with SHAP.
"RiskLens" is a fictional demo brand, not a real bank.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from creditrisk import config  # noqa: E402
from creditrisk.explain import contributions  # noqa: E402
from creditrisk.features import add_features  # noqa: E402

st.set_page_config(page_title="RiskLens · Card Underwriting (demo)", page_icon="🏦", layout="wide")

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
# The data covers Apr-Sep 2005. Month 1 (PAY_1, BILL_AMT1, PAY_AMT1) = Sep 2005.
MONTHS = ["Sep 2005", "Aug 2005", "Jul 2005", "Jun 2005", "May 2005", "Apr 2005"]
PAY_STATUS = {
    -2: "No balance / card not used",
    -1: "Paid in full",
    0: "Paid minimum due",
    1: "1 month late",
    2: "2 months late",
    3: "3 months late",
    4: "4 months late",
    5: "5 months late",
    6: "6 months late",
    7: "7 months late",
    8: "8+ months late",
}
STATUS_FROM_LABEL = {v: k for k, v in PAY_STATUS.items()}

# Risk grades on a fixed PD scale (like a bank's internal rating scale).
GRADES = [
    ("A", 0.00, 0.05, "Very low"),
    ("B", 0.05, 0.10, "Low"),
    ("C", 0.10, 0.16, "Moderate"),
    ("D", 0.16, 0.35, "High"),
    ("E", 0.35, 1.00, "Very high"),
]
GRADE_COLORS = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#0f4a96"]  # one-hue ordinal ramp
LGD = 0.80          # assumed loss given default for unsecured card debt
RAISE, LOWER = "#dc3c3d", "#257de0"
BILL_COLOR, PAID_COLOR = "#257de0", "#00b894"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select { font-family: 'Inter', system-ui, -apple-system, sans-serif; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e3e8f0; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }

.brand-bar { background: linear-gradient(100deg, #0b1f44 0%, #143a7b 100%); color: #fff;
  border-radius: 16px; padding: 16px 24px; display: flex; align-items: center;
  justify-content: space-between; margin-bottom: 18px; box-shadow: 0 6px 20px rgba(11,31,68,.18); }
.brand-left { display: flex; gap: 14px; align-items: center; }
.brand-name { font-weight: 700; font-size: 1.2rem; }
.brand-sub { opacity: .78; font-size: .82rem; margin-top: 2px; }
.brand-right { display: flex; gap: 10px; align-items: center; font-size: .8rem; opacity: .95; }
.pill-demo { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28);
  padding: 3px 10px; border-radius: 999px; font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; }

[class*="st-key-card"] { background: #ffffff; border: 1px solid #e3e8f0; border-radius: 16px;
  padding: 18px 20px 14px 20px; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
.section-title { font-size: .78rem; font-weight: 600; color: #64748b; text-transform: uppercase;
  letter-spacing: .07em; margin: 0 0 6px 0; }
.case-id { font-size: 1.45rem; font-weight: 700; color: #0f172a; }
.case-meta { color: #64748b; font-size: .88rem; }
.tag { display: inline-block; background: #eef2ff; color: #1e3a8a; border-radius: 6px;
  padding: 2px 8px; font-size: .75rem; font-weight: 600; margin-right: 6px; }

.pd-label { color: #64748b; font-size: .8rem; }
.pd-big { font-size: 2.8rem; font-weight: 700; line-height: 1.05; color: #0f172a; }
.grade-chip { display: inline-flex; align-items: center; justify-content: center; width: 44px; height: 44px;
  border-radius: 12px; font-weight: 700; font-size: 1.35rem; color: #fff; }
.decision { display: inline-flex; gap: 8px; align-items: center; border-radius: 999px;
  padding: 7px 16px; font-weight: 600; border: 1px solid; font-size: .95rem; }
.decision.approve { background: #e8f7eb; color: #006c10; border-color: #0aac23; }
.decision.refer   { background: #fff6e0; color: #7a4d00; border-color: #fbb315; }
.decision.decline { background: #fdecec; color: #a51f20; border-color: #dc3c3d; }

.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; margin-top: 6px; }
.kpi-grid.four { grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }
.kpi { background: #f8fafc; border: 1px solid #e3e8f0; border-radius: 12px; padding: 10px 12px; }
.kpi .lbl { color: #64748b; font-size: .72rem; text-transform: uppercase; letter-spacing: .05em; }
.kpi .val { font-size: clamp(1.02rem, 1.5vw, 1.25rem); font-weight: 650; color: #0f172a; margin-top: 2px; white-space: nowrap; }
.kpi .sub { color: #94a3b8; font-size: .72rem; }

.reason { display: flex; gap: 10px; align-items: flex-start; padding: 7px 0; border-bottom: 1px solid #eef2f7; font-size: .9rem; color: #0f172a; }
.reason:last-child { border-bottom: none; }
.reason .ico { font-weight: 700; width: 18px; text-align: center; }
.reason .ico.up { color: #dc3c3d; } .reason .ico.down { color: #0a8a1f; }
.reason .code { margin-left: auto; color: #94a3b8; font-size: .75rem; font-variant-numeric: tabular-nums; }
.footnote { color: #94a3b8; font-size: .76rem; }
</style>
"""

LOGO = """<svg width="38" height="38" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
<rect width="40" height="40" rx="10" fill="rgba(255,255,255,0.12)"/>
<path d="M20 7 L31 11 V19 C31 26 26.5 31 20 33 C13.5 31 9 26 9 19 V11 Z" fill="none" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"/>
<path d="M14.5 20 L18.5 24 L26 16.5" fill="none" stroke="#7dd3fc" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    if not config.MODEL_BUNDLE.exists():
        st.error("Model not found. Run `python scripts/train.py` first.")
        st.stop()
    return joblib.load(config.MODEL_BUNDLE)


@st.cache_data
def load_metrics():
    return json.loads(config.METRICS_JSON.read_text()) if config.METRICS_JSON.exists() else None


bundle = load_bundle()
metrics = load_metrics()
model = bundle["model"]
NEW_APP = "New application"
cases = dict(bundle["examples"])
cases[NEW_APP] = {k: float(v) for k, v in bundle["train_medians"].items()}


def grade_of(p: float):
    for i, (g, lo, hi, name) in enumerate(GRADES):
        if p < hi or i == len(GRADES) - 1:
            return i, g, name
    return len(GRADES) - 1, "E", "Very high"


def score(raw: pd.DataFrame):
    X = add_features(raw)[bundle["features"]]
    return X, model.predict_proba(X)[:, 1]


@st.cache_data
def queue_grades():
    raw = pd.DataFrame(list(bundle["examples"].values()))
    _, p = score(raw)
    return {cid: grade_of(float(pi))[1] for cid, pi in zip(bundle["examples"], p)}


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def money(x):
    return f"NT$ {x:,.0f}"


def describe(feature: str, v: float) -> str:
    """Plain-language reason text, like a lender's reason codes."""
    if feature.startswith("PAY_AMT"):
        return f"Payment made in {MONTHS[int(feature[-1]) - 1]}: {money(v)}"
    if feature.startswith("BILL_AMT"):
        return f"Statement balance in {MONTHS[int(feature[-1]) - 1]}: {money(v)}"
    if feature.startswith("PAY_"):
        return f"Repayment status in {MONTHS[int(feature[-1]) - 1]}: {PAY_STATUS.get(int(v), v).lower()}"
    text = {
        "LIMIT_BAL": lambda: f"Credit limit of {money(v)}",
        "EDUCATION": lambda: f"Education: {config.EDUCATION_LABELS.get(int(v), 'other')}",
        "months_late_count": lambda: (f"Paid late in {int(v)} of the last 6 months" if v > 0
                                      else "No late payments in the last 6 months"),
        "max_months_late": lambda: (f"Worst delay in 6 months: {int(v)} month(s)" if v > 0
                                    else "No late payments in the last 6 months"),
        "months_paid_full": lambda: (f"Paid in full in {int(v)} of the last 6 months" if v > 0
                                     else "Never paid the full balance in the last 6 months"),
        "months_no_use": lambda: (f"Card not used in {int(v)} of the last 6 months" if v > 0
                                  else "Card used every month"),
        "util_recent": lambda: f"Current utilisation: {pct(v, 0)} of limit",
        "util_avg_6m": lambda: f"Average utilisation: {pct(v, 0)} of limit",
        "util_max_6m": lambda: f"Peak utilisation: {pct(v, 0)} of limit",
        "pay_to_bill_ratio_6m": lambda: f"Repaid {pct(v, 0)} of amounts billed (6 months)",
        "bill_growth": lambda: f"Balance change over 6 months: {100 * v:+.0f}% of limit",
        "pay_recent_to_limit": lambda: f"Latest payment equals {pct(v)} of limit",
    }
    return text[feature]() if feature in text else feature


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------
def grade_scale_chart(p: float, threshold: float) -> alt.Chart:
    """Equal-width grade bands A-E with a marker for this applicant (like a score bar)."""
    def pos(x):
        i, _, _ = grade_of(x)
        _, lo, hi, _ = GRADES[i]
        return i + min(max((x - lo) / (hi - lo), 0.0), 1.0)

    seg = pd.DataFrame([{"x0": i, "x1": i + 1, "xm": i + 0.5, "grade": g, "name": n,
                         "range": f"{pct(lo, 0)}–{pct(hi, 0)}" if i < 4 else f"{pct(lo, 0)}+"}
                        for i, (g, lo, hi, n) in enumerate(GRADES)])
    x = alt.X("x0:Q", scale=alt.Scale(domain=[0, 5]), axis=None)
    bands = alt.Chart(seg).mark_rect(cornerRadius=5, stroke="white", strokeWidth=3).encode(
        x=x, x2="x1:Q", y=alt.value(20), y2=alt.value(48),
        color=alt.Color("grade:N", scale=alt.Scale(domain=[g[0] for g in GRADES], range=GRADE_COLORS), legend=None),
        tooltip=[alt.Tooltip("grade:N", title="Grade"), alt.Tooltip("name:N", title="Risk"),
                 alt.Tooltip("range:N", title="PD range")],
    )
    letters = alt.Chart(seg).mark_text(fontWeight="bold", fontSize=13).encode(
        x=alt.X("xm:Q", scale=alt.Scale(domain=[0, 5])), y=alt.value(34), text="grade:N",
        color=alt.condition(alt.datum.x0 >= 3, alt.value("white"), alt.value("#0f172a")),
    )
    ranges = alt.Chart(seg).mark_text(fontSize=10, color="#64748b").encode(
        x=alt.X("xm:Q", scale=alt.Scale(domain=[0, 5])), y=alt.value(62), text="range:N")
    pt = pd.DataFrame({"x": [pos(p)], "label": [f"This applicant: {pct(p)}"], "t": [pos(threshold)]})
    marker = alt.Chart(pt).mark_point(shape="triangle-down", filled=True, size=170, color="#0f172a").encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[0, 5])), y=alt.value(11), tooltip=["label:N"])
    cutoff = alt.Chart(pt).mark_rule(strokeDash=[4, 3], color="#0f172a", strokeWidth=1.5).encode(
        x=alt.X("t:Q", scale=alt.Scale(domain=[0, 5])), y=alt.value(16), y2=alt.value(52),
        tooltip=[alt.Tooltip("t:Q", title="Approval cut-off (band position)", format=".2f")])
    return ((bands + letters + ranges + cutoff + marker).properties(height=70)
            .configure(background="#ffffff").configure_view(strokeWidth=0))


def history_chart(hist: pd.DataFrame) -> alt.Chart:
    long = hist.melt(id_vars="Month", value_vars=["Statement balance", "Payment made"],
                     var_name="Series", value_name="Amount")
    order = MONTHS[::-1]  # oldest -> newest, left to right
    return (
        alt.Chart(long)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Month:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Series:N", sort=["Statement balance", "Payment made"]),
            y=alt.Y("Amount:Q", title="NT$", axis=alt.Axis(format="~s", gridColor="#eef2f7")),
            color=alt.Color("Series:N", scale=alt.Scale(domain=["Statement balance", "Payment made"],
                                                        range=[BILL_COLOR, PAID_COLOR]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Month:N", "Series:N", alt.Tooltip("Amount:Q", format=",.0f", title="NT$")],
        )
        .properties(height=260)
        .properties(autosize=alt.AutoSizeParams(type="fit", contains="padding"))
        .configure(background="#ffffff")
        .configure_view(strokeWidth=0)
        .configure_axis(domainColor="#cbd5e1", labelColor="#475569", titleColor="#64748b")
    )


def shap_chart(top: pd.Series) -> alt.Chart:
    df = pd.DataFrame({
        "factor": list(top.index),
        "impact": top.values,
        "effect": ["Raises risk" if v > 0 else "Lowers risk" for v in top.values],
    })
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, height=16)
        .encode(
            x=alt.X("impact:Q", title="contribution to risk score (log-odds)",
                    axis=alt.Axis(gridColor="#eef2f7")),
            y=alt.Y("factor:N", sort=list(df["factor"]), title=None,
                    axis=alt.Axis(labelLimit=340, labelOverlap=False, labelFontSize=11.5)),
            color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                        range=[RAISE, LOWER]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("factor:N", title="Factor"),
                     alt.Tooltip("impact:Q", title="Contribution", format="+.3f"), "effect:N"],
        )
        .properties(height=alt.Step(30))
        .properties(autosize=alt.AutoSizeParams(type="fit", contains="padding"))
        .configure(background="#ffffff")
        .configure_view(strokeWidth=0)
        .configure_axis(domainColor="#cbd5e1", labelColor="#334155", titleColor="#64748b")
    )


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f"""<div class="brand-bar">
      <div class="brand-left">{LOGO}
        <div><div class="brand-name">RiskLens</div>
             <div class="brand-sub">Card underwriting console · Credit line review</div></div>
      </div>
      <div class="brand-right"><span class="pill-demo">Demo · fictional bank</span>
        <span>Model: XGBoost PD v1 · test ROC-AUC {bundle['test_metrics']['roc_auc']:.3f}</span></div>
    </div>""",
    unsafe_allow_html=True,
)

grades = queue_grades()
with st.sidebar:
    st.markdown("#### Application queue")
    st.caption("Real anonymised cardholders from the held-out test set (UCI data, 2005).")
    wanted = st.query_params.get("case")  # e.g. ?case=APP-68120 opens that application
    case = st.radio(
        "Select an application", list(cases), label_visibility="collapsed",
        index=list(cases).index(wanted) if wanted in cases else 0,
        format_func=lambda c: f"＋ {c}" if c == NEW_APP else f"{c}  ·  limit {money(cases[c]['LIMIT_BAL'])}  ·  grade {grades[c]}",
    )
    st.divider()
    st.markdown("#### Credit policy")
    default_ratio = bundle["cost_fn"] / bundle["cost_fp"]
    ratio = st.slider("Cost of a missed default vs. a lost good customer", 1.0, 15.0,
                      float(default_ratio), 0.5, format="%.1f×",
                      help="Sets the approval cut-off. At the default 5× we use the cut-off tuned on "
                           "validation data; otherwise 1 / (1 + ratio), valid because the model is calibrated.")
    threshold = bundle["threshold"] if ratio == default_ratio else 1.0 / (1.0 + ratio)
    decline_cut = st.slider("Auto-decline above PD", min_value=float(round(threshold + 0.01, 2)),
                            max_value=0.95, value=max(0.35, round(threshold + 0.01, 2)), step=0.01,
                            format="%.2f",
                            help="Between the approval cut-off and this value, the case is referred to a human underwriter.")
    st.markdown(
        f"<div class='kpi-grid'><div class='kpi'><div class='lbl'>Approve below</div><div class='val'>{pct(threshold)}</div></div>"
        f"<div class='kpi'><div class='lbl'>Decline from</div><div class='val'>{pct(decline_cut, 0)}</div></div></div>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("⚖️ Sex, marital status and age are **not** collected or used by the model "
               "(fair-lending rules). They are only used offline for the bias audit.")
    st.caption("Educational demo. Not a real lender and not financial advice.")

base = cases[case]
tab_review, tab_model, tab_gov = st.tabs(["Application review", "Model performance", "Fairness & governance"])

# ---------------------------- Application review --------------------------
with tab_review:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(key="card_applicant"):
            st.markdown("<div class='section-title'>Application</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='case-id'>{case}</div>"
                f"<div class='case-meta'><span class='tag'>Credit line review</span>"
                f"<span class='tag'>Existing cardholder</span>Latest statement: {MONTHS[0]}</div>",
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            limit = c1.number_input("Current credit limit (NT$)", 10_000, 1_000_000,
                                    int(base["LIMIT_BAL"]), 10_000, key=f"{case}_limit")
            edu_keys = list(config.EDUCATION_LABELS)
            education = c2.selectbox("Education", edu_keys, index=edu_keys.index(int(base["EDUCATION"])),
                                     format_func=lambda k: config.EDUCATION_LABELS[k].capitalize(),
                                     key=f"{case}_edu")

        with st.container(key="card_history"):
            st.markdown("<div class='section-title'>Statement history (last 6 months, newest first)</div>",
                        unsafe_allow_html=True)
            hist0 = pd.DataFrame({
                "Month": MONTHS,
                "Repayment status": [PAY_STATUS[int(base[f"PAY_{i}"])] for i in range(1, 7)],
                "Statement balance": [int(base[f"BILL_AMT{i}"]) for i in range(1, 7)],
                "Payment made": [int(base[f"PAY_AMT{i}"]) for i in range(1, 7)],
            })
            hist = st.data_editor(
                hist0, key=f"{case}_hist", hide_index=True, use_container_width=True, num_rows="fixed",
                column_config={
                    "Month": st.column_config.TextColumn(disabled=True, width=80),
                    "Repayment status": st.column_config.SelectboxColumn(
                        options=list(PAY_STATUS.values()), required=True, width=175),
                    "Statement balance": st.column_config.NumberColumn(
                        "Balance (NT$)", min_value=-500_000, max_value=2_000_000, step=1, format="localized", width=115),
                    "Payment made": st.column_config.NumberColumn(
                        "Paid (NT$)", min_value=0, max_value=2_000_000, step=1, format="localized", width=115),
                },
            )
            st.caption("Click a cell to edit it. The decision updates instantly.")

    # Build the model input from the form
    hist = hist.fillna({"Statement balance": 0, "Payment made": 0, "Repayment status": PAY_STATUS[0]})
    row = {"LIMIT_BAL": limit, "EDUCATION": education}
    for i in range(6):
        row[f"PAY_{i + 1}"] = STATUS_FROM_LABEL[hist.loc[i, "Repayment status"]]
        row[f"BILL_AMT{i + 1}"] = float(hist.loc[i, "Statement balance"])
        row[f"PAY_AMT{i + 1}"] = float(hist.loc[i, "Payment made"])
    X, p = score(pd.DataFrame([row]))
    prob = float(p[0])
    gi, grade, grade_name = grade_of(prob)
    feats = X.iloc[0]

    if prob < threshold:
        decision, css, icon, note = "Approve", "approve", "✓", "Risk is below the approval cut-off."
    elif prob < decline_cut:
        decision, css, icon, note = "Refer to underwriter", "refer", "!", "Between the cut-offs: a person should review this case."
    else:
        decision, css, icon, note = "Decline", "decline", "✕", "Risk is above the auto-decline level."
    ead = max(row["BILL_AMT1"], 0.0)
    exp_loss = prob * LGD * ead

    with right:
        with st.container(key="card_decision"):
            st.markdown("<div class='section-title'>Model recommendation</div>", unsafe_allow_html=True)
            st.markdown(
                f"""<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">
                  <div><div class="pd-label">Probability of default (next month)</div>
                       <div class="pd-big">{pct(prob)}</div>
                       <div class="pd-label">Portfolio average {pct(bundle['base_rate'], 0)}</div></div>
                  <div style="text-align:center"><div class="grade-chip" style="background:{GRADE_COLORS[gi]};
                       color:{'#fff' if gi >= 3 else '#0f172a'}">{grade}</div>
                       <div class="pd-label" style="margin-top:4px">{grade_name} risk</div></div>
                </div>
                <div style="margin:14px 0 4px 0"><span class="decision {css}">{icon}&nbsp; {decision}</span></div>
                <div class="pd-label">{note}</div>""",
                unsafe_allow_html=True,
            )
            st.altair_chart(grade_scale_chart(prob, threshold), use_container_width=True, theme=None)
            st.markdown(
                f"""<div class="kpi-grid">
                  <div class="kpi"><div class="lbl">Expected loss</div><div class="val">{money(exp_loss)}</div>
                       <div class="sub">PD × LGD {LGD:.0%} × balance</div></div>
                  <div class="kpi"><div class="lbl">Utilisation</div><div class="val">{pct(feats['util_recent'], 0)}</div>
                       <div class="sub">balance ÷ limit</div></div>
                  <div class="kpi"><div class="lbl">Late months</div><div class="val">{int(feats['months_late_count'])} / 6</div>
                       <div class="sub">worst delay {int(feats['max_months_late'])} mo</div></div>
                  <div class="kpi"><div class="lbl">Repaid</div><div class="val">{pct(min(feats['pay_to_bill_ratio_6m'], 1.0), 0)}</div>
                       <div class="sub">of amounts billed</div></div>
                </div>""",
                unsafe_allow_html=True,
            )

        # Group SHAP values by their plain-language text, so two features that say the
        # same thing (e.g. "no late payments") appear once with their combined effect.
        raw_contrib = contributions(model, X).iloc[0].drop("bias")
        contrib = raw_contrib.groupby([describe(f, feats[f]) for f in raw_contrib.index]).sum()
        ups = contrib[contrib > 0.02].sort_values(ascending=False).head(4)
        downs = contrib[contrib < -0.02].sort_values().head(3)
        with st.container(key="card_reasons"):
            st.markdown("<div class='section-title'>Key factors (reason codes)</div>", unsafe_allow_html=True)
            items = "".join(
                f"<div class='reason'><span class='ico up'>▲</span>{f}"
                f"<span class='code'>R{n + 1:02d}</span></div>" for n, f in enumerate(ups.index))
            items += "".join(
                f"<div class='reason'><span class='ico down'>▼</span>{f}</div>"
                for f in downs.index)
            st.markdown(items or "<div class='pd-label'>No strong factors.</div>", unsafe_allow_html=True)
            st.markdown("<div class='footnote'>▲ raises risk &nbsp;·&nbsp; ▼ lowers risk &nbsp;·&nbsp; "
                        "R-codes = reasons for an adverse-action notice</div>", unsafe_allow_html=True)


    with left:
        with st.container(key="card_chart_hist"):
            st.markdown("<div class='section-title'>Balance vs. payments</div>", unsafe_allow_html=True)
            st.altair_chart(history_chart(hist), use_container_width=True, theme=None)

    with st.container(key="card_chart_shap"):
        st.markdown("<div class='section-title'>Why this score: contribution of each factor (SHAP)</div>",
                    unsafe_allow_html=True)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(10)
        st.altair_chart(shap_chart(top), use_container_width=True, theme=None)


# ---------------------------- Model performance ----------------------------
FIG = config.FIGURES_DIR
with tab_model:
    m = bundle["test_metrics"]
    c = m["at_chosen_threshold"]
    st.markdown(
        f"""<div class="kpi-grid four">
          <div class="kpi"><div class="lbl">ROC-AUC</div><div class="val">{m['roc_auc']:.3f}</div>
               <div class="sub">95% CI {m['roc_auc_95ci'][0]:.3f}–{m['roc_auc_95ci'][1]:.3f}</div></div>
          <div class="kpi"><div class="lbl">PR-AUC</div><div class="val">{m['pr_auc']:.3f}</div>
               <div class="sub">random model = {m['base_rate']:.2f}</div></div>
          <div class="kpi"><div class="lbl">Defaults caught</div><div class="val">{pct(c['recall'])}</div>
               <div class="sub">recall at cut-off {c['threshold']:.2f}</div></div>
          <div class="kpi"><div class="lbl">Calibration error</div><div class="val">{m['ece']:.3f}</div>
               <div class="sub">Brier {m['brier']:.4f}</div></div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.write("")
    if metrics:
        rows = []
        for name, mm in metrics["test_metrics"].items():
            cc = mm["at_chosen_threshold"]
            rows.append({"Model": name, "ROC-AUC": f"{mm['roc_auc']:.3f}", "PR-AUC": f"{mm['pr_auc']:.3f}",
                         "Brier": f"{mm['brier']:.4f}", "Cut-off": f"{cc['threshold']:.2f}",
                         "Recall": pct(cc["recall"]), "Precision": pct(cc["precision"]),
                         "Approval rate": pct(cc["approval_rate"]),
                         "Cost / applicant": f"{cc['expected_cost_per_applicant']:.3f}"})
        st.markdown("<div class='section-title'>Test set: 6,000 clients never used in training</div>",
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    g1, g2 = st.columns(2, gap="large")
    for col, (img, cap) in zip([g1, g2, g1, g2], [
        ("roc_pr_curves.png", "Ranking quality: XGBoost beats the logistic-regression scorecard."),
        ("calibration.png", "Calibration: predicted PDs match observed default rates."),
        ("cost_vs_threshold.png", "Cut-off chosen where expected cost is lowest (FN = 5 × FP)."),
        ("shap_importance_bar.png", "Main drivers across the whole portfolio."),
    ]):
        if (FIG / img).exists():
            with col:
                st.image(str(FIG / img), caption=cap, use_container_width=True)

# ---------------------------- Fairness & governance ------------------------
with tab_gov:
    if metrics:
        fair = metrics["fairness"]
        names = {"sex": "Sex", "marriage": "Marital status", "age_band": "Age band"}
        tiles = "".join(
            f"<div class='kpi'><div class='lbl'>{names[k]}: DI ratio</div>"
            f"<div class='val'>{v['disparate_impact_ratio']:.2f}</div>"
            f"<div class='sub'>{'✓ above' if v['disparate_impact_ratio'] >= 0.8 else '✕ below'} 0.80 four-fifths rule · "
            f"FPR gap {100 * v['fpr_gap']:.1f} pts</div></div>" for k, v in fair.items())
        st.markdown(f"<div class='kpi-grid' style='grid-template-columns:repeat(auto-fit,minmax(220px,1fr))'>{tiles}</div>",
                    unsafe_allow_html=True)
        st.write("")
        rows = [{"Attribute": names[k], "Group": r["group"], "Clients": r["n"],
                 "Actual default rate": pct(r["actual_default_rate"]),
                 "Mean predicted PD": pct(r["mean_predicted_risk"]),
                 "Approval rate": pct(r["approval_rate"]),
                 "Good payers declined (FPR)": pct(r["fpr"]),
                 "Defaults caught (TPR)": pct(r["tpr"])}
                for k, v in fair.items() for r in v["table"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if (FIG / "fairness_by_group.png").exists():
        st.image(str(FIG / "fairness_by_group.png"), use_container_width=True)

    with st.container(key="card_modelcard"):
        st.markdown("<div class='section-title'>Model card</div>", unsafe_allow_html=True)
        st.markdown(
            "- **Purpose:** estimate the probability that an existing cardholder misses next month's payment "
            "(behavioural PD), to support credit-line reviews.\n"
            "- **Data:** UCI *Default of Credit Card Clients* (Yeh & Lien, 2009), 30,000 clients of one "
            "Taiwanese bank, Apr–Sep 2005, CC BY 4.0. Split 60/20/20, stratified.\n"
            "- **Model:** XGBoost (140 trees, depth 5), compared against a logistic-regression scorecard.\n"
            "- **Protected attributes:** sex, marital status and age are excluded from the inputs and used "
            "only for this audit. Findings: risk is slightly under-predicted for married clients and "
            "over-predicted for single clients (a proxy effect).\n"
            "- **Human oversight:** cases between the two cut-offs go to a human underwriter.\n"
            "- **Limitations:** 2005 data from one market (distribution shift), no income or bureau data, "
            "cost ratio and LGD are assumptions. Not for real lending decisions."
        )
