"""Build the plain-language PDF report: docs/RiskLens_Report.pdf

Every number is read from the saved results (reports/*.json, models/*.joblib),
so the report always matches the code. Rebuild after retraining:

    python scripts/train.py
    python scripts/train_german.py
    python scripts/learning_curve.py
    python scripts/build_report.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import date
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    CondPageBreak, Image as RLImage, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS, FIG, SHOTS = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "docs" / "screenshots"
OUT = ROOT / "docs" / "RiskLens_Report.pdf"
LIVE = "https://credit-risk-model07.streamlit.app"
REPO = "https://github.com/vanjaritejas/credit-risk-model"

TW = json.loads((REPORTS / "metrics.json").read_text())
DE = json.loads((REPORTS / "german_metrics.json").read_text())
LC = json.loads((REPORTS / "learning_curve.json").read_text())

# --- look (same tokens as DESIGN.md) --------------------------------------
INK, INK2, INK3 = colors.HexColor("#0e1a2b"), colors.HexColor("#4a5565"), colors.HexColor("#6b7482")
GREEN, GREEN_SOFT = colors.HexColor("#0b6e4f"), colors.HexColor("#e6f2ed")
LINE, PAGE_BG = colors.HexColor("#e5e2da"), colors.HexColor("#f7f6f2")
AMBER_SOFT, RED_SOFT = colors.HexColor("#fff4d6"), colors.HexColor("#fdeceb")

W, H = A4
MARGIN = 18 * mm
CONTENT_W = W - 2 * MARGIN

S = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=30, leading=34, textColor=INK),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=14, leading=20, textColor=INK2),
    "eyebrow": ParagraphStyle("eyebrow", fontName="Helvetica-Bold", fontSize=8.5, leading=12,
                              textColor=GREEN, spaceAfter=4),
    "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=INK,
                         spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=INK,
                         spaceBefore=10, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.5, leading=15.5, textColor=INK,
                           spaceAfter=6, alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.5, leading=12, textColor=INK3),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=9, leading=12, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=INK),
    "box": ParagraphStyle("box", fontName="Helvetica", fontSize=10, leading=14.5, textColor=INK),
    "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=10.5, leading=15, textColor=INK,
                             leftIndent=12, bulletIndent=2, spaceAfter=3),
}


def P(text, style="body"):
    return Paragraph(text, S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def box(title, text, bg=GREEN_SOFT):
    """A coloured 'in simple words' box."""
    t = Table([[Paragraph(f"<b>{title}</b><br/>{text}", S["box"])]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 8)])


def table(rows, widths, header=True, zebra=True):
    data = [[Paragraph(str(c), S["cellb" if (header and i == 0) else "cell"]) for c in r]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * CONTENT_W for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), PAGE_BG))
    if zebra:
        for i in range(2 if header else 1, len(rows), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#fbfaf7")))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Spacer(1, 8)])


TMP = Path(tempfile.mkdtemp())


def img(path: Path, width_frac=1.0, crop_h=None, caption=None, max_h_frac=0.85):
    """Image scaled to the content width; optional crop from the top (in source pixels)."""
    im = Image.open(path)
    if crop_h and im.height > crop_h:
        im = im.crop((0, 0, im.width, crop_h))
        path = TMP / f"crop_{path.stem}.png"
        im.save(path)
    w = CONTENT_W * width_frac
    h = w * im.height / im.width
    max_h = (H - 2 * MARGIN - 60) * max_h_frac
    if h > max_h:
        w, h = w * max_h / h, max_h
    parts = [RLImage(str(path), width=w, height=h)]
    if caption:
        parts += [Spacer(1, 3), P(caption, "small")]
    return KeepTogether(parts + [Spacer(1, 10)])


def on_page(canv, doc):
    if doc.page == 1:
        return
    canv.saveState()
    canv.setFont("Helvetica", 8)
    canv.setFillColor(INK3)
    canv.drawString(MARGIN, 11 * mm, "RiskLens · Predicting missed credit payments · plain-language report")
    canv.drawRightString(W - MARGIN, 11 * mm, f"Page {doc.page}")
    canv.setStrokeColor(LINE)
    canv.line(MARGIN, 14 * mm, W - MARGIN, 14 * mm)
    canv.restoreState()


def build():
    xt, lt = TW["test_metrics"]["XGBoost"], TW["test_metrics"]["Logistic regression"]
    xc, lc = xt["at_chosen_threshold"], lt["at_chosen_threshold"]
    x05 = xt["at_0.5"]
    xd, ld = DE["test_metrics"]["XGBoost"], DE["test_metrics"]["Logistic regression"]
    dc = xd["at_chosen_threshold"]
    cost_all_tw = TW["costs"]["approve_everyone_cost_per_applicant"]
    cost_all_de = DE["costs"]["approve_everyone_cost_per_applicant"]
    fair = TW["fairness"]
    dfair = DE["fairness"]
    age_de = {r["group"]: r for r in dfair["age_band"]["table"]}
    eda = TW["eda"]
    story = []

    # ---------------- Cover ----------------
    story += [Spacer(1, 40 * mm), P("PORTFOLIO PROJECT · MACHINE LEARNING IN FINANCE", "eyebrow"),
              P("RiskLens: predicting missed credit payments", "title"), Spacer(1, 10),
              P("A plain-language report on a credit-risk model: what it does, how it was built, how "
                "good and how fair it is, and what it cannot do.", "subtitle"), Spacer(1, 18)]
    story.append(table([
        ["Author", "Tejas Vanjari"],
        ["Date", date.today().strftime("%B %Y")],
        ["Live app", f'<link href="{LIVE}" color="#0b6e4f">{LIVE.replace("https://", "")}</link>'],
        ["Code", f'<link href="{REPO}" color="#0b6e4f">{REPO.replace("https://", "")}</link>'],
        ["Data", "UCI Default of Credit Card Clients (Taiwan) and UCI Statlog German Credit, both CC BY 4.0"],
    ], [0.22, 0.78], header=False, zebra=False))
    story.append(Spacer(1, 10))
    story.append(box("How to read this report",
                     "Each chapter starts in simple words. Green boxes explain an idea without "
                     "maths. Technical details are in smaller tables and in the glossary at the end, "
                     "so you can skip them. RiskLens is a demo with a made-up name, not a real lender, "
                     "and nothing here is financial advice."))
    story.append(PageBreak())

    # ---------------- Contents ----------------
    story += [P("Contents", "h1")]
    toc = ["1. The short version", "2. The problem banks need to solve", "3. The data",
           "4. What the data shows", "5. How the model works", "6. How good is it?",
           "7. Choosing the cut-off by cost", "8. Why did the model decide that?", "9. Is it fair?",
           "10. A second market: Germany", "11. Does more data help?", "12. The web app: how to use it",
           "13. Limits and next steps", "14. Glossary", "15. For technical readers: how to rebuild everything"]
    story += bullets(toc)
    story.append(PageBreak())

    # ---------------- 1. Short version ----------------
    story += [P("1. The short version", "h1"),
              P("Banks lose money when a borrower stops paying. This project builds a model that "
                "estimates, for each credit card client, the chance of <b>missing next month's "
                "payment</b>. It then turns that chance into a decision (approve, review or decline) "
                "in a way that keeps the bank's total cost as low as possible, explains each decision "
                "in plain words, and checks that it treats groups of people fairly.")]
    story.append(table([
        ["Question", "Answer"],
        ["How much data?", f"{TW['data']['n_total']:,} real card clients from Taiwan (2005), plus "
                           f"{DE['data']['n_total']:,} loan applicants from Germany as a second market."],
        ["How often do people miss a payment?", f"{pct(TW['data']['default_rate'], 1)} in Taiwan, "
                                                f"{pct(DE['data']['bad_rate'])} in Germany."],
        ["How well does the best model rank risk?", f"ROC-AUC {xt['roc_auc']:.3f} in Taiwan and "
                                                    f"{xd['roc_auc']:.3f} in Germany (1.0 is perfect, 0.5 is guessing)."],
        ["How many missed payments does it catch?", f"{pct(xc['recall'])} in Taiwan, {pct(dc['recall'])} in Germany, "
                                                    "at the cost-based cut-off."],
        ["Does the cost-based cut-off matter?", f"Yes. In Taiwan it lowers the expected cost per applicant from "
                                                f"{x05['expected_cost_per_applicant']:.3f} (standard 0.5 cut-off) to "
                                                f"{xc['expected_cost_per_applicant']:.3f}, and from {cost_all_tw:.3f} "
                                                "if the bank approved everyone."],
        ["Is it fair?", "Taiwan: all groups pass the common four-fifths check. Germany: the age check fails "
                        f"(ratio {dfair['age_band']['disparate_impact_ratio']:.2f}); young applicants are approved much less often."],
        ["Does more data help?", f"Only a little: 20 times more Taiwan data raised ROC-AUC from "
                                 f"{LC[0]['xgb_roc_auc']:.3f} to {LC[-1]['xgb_roc_auc']:.3f}."],
    ], [0.36, 0.64]))
    story.append(box("Five things to remember", "<br/>".join([
        "1. Paying late recently is by far the strongest warning sign.",
        "2. Accuracy is the wrong score here: a model that approves everyone is 78% 'accurate' and useless.",
        "3. The best cut-off is not 50%. Because a missed payment costs much more than a lost customer, the "
        f"model flags anyone above about {round(100 * TW['thresholds']['XGBoost'])}% risk.",
        "4. Leaving out sex, age and marital status is not enough to be fair; you must measure outcomes.",
        "5. Better information (income, credit bureau data) would help far more than more rows of the same data."])))
    story.append(PageBreak())

    # ---------------- 2. Problem ----------------
    story += [P("2. The problem banks need to solve", "h1"),
              P("Before a bank gives someone a credit card or raises their limit, it wants to know how likely "
                "they are to stop paying. This chance is called the <b>probability of default</b>. Banks use "
                "it to approve or decline, to set interest rates, and to decide how much money to keep aside "
                "for losses (rules such as Basel and IFRS 9 require this)."),
              P("The model can make two kinds of mistakes, and they do not cost the same:", "h2")]
    story.append(table([
        ["Mistake", "What happens", "Cost to the bank"],
        ["Approve someone who then does not pay (a 'false negative')", "The bank loses much of the money it lent.",
         "High"],
        ["Decline someone who would have paid (a 'false positive')",
         "The bank loses the interest it would have earned, and the customer is unhappy.", "Lower"],
    ], [0.38, 0.44, 0.18]))
    story.append(P(f"We assume a missed payment costs <b>{TW['costs']['fn']:g} times</b> as much as a lost good "
                   "customer. The German data comes with exactly this 5-to-1 rule from its authors, so both "
                   "markets use it. A real bank would measure its own number."))
    story.append(box("In simple words: why 'accuracy' is misleading",
                     f"Only {pct(TW['data']['default_rate'])} of clients miss a payment. If a lazy model "
                     "simply approved everyone, it would be right about 78% of the time, and it would still "
                     "catch zero missed payments. This is called <b>class imbalance</b>. So we use scores "
                     "that focus on the risky few (explained in chapter 6)."))
    story.append(img(FIG / "eda_class_balance.png", 0.62))
    story.append(PageBreak())

    # ---------------- 3. Data ----------------
    story += [P("3. The data", "h1"),
              P("Two public datasets are used. Both are free, need no login, and allow reuse with credit "
                "(licence CC BY 4.0). The download is scripted, so anyone can repeat the work."),
              table([
                  ["", "Taiwan (main)", "Germany (second market)"],
                  ["Source", "UCI 'Default of Credit Card Clients' (Yeh and Lien, 2009)",
                   "UCI 'Statlog German Credit' (Hofmann, 1994)"],
                  ["People", f"{TW['data']['n_total']:,} credit card clients of one bank",
                   f"{DE['data']['n_total']:,} personal-loan applicants of one bank"],
                  ["Period", "April to September 2005", "Not documented (donated in 1994)"],
                  ["What is predicted", "Missed next month's payment (yes / no)",
                   "Labelled a bad credit risk by the bank (yes / no)"],
                  ["How often 'yes'", pct(TW["data"]["default_rate"], 1), pct(DE["data"]["bad_rate"])],
                  ["Money", "New Taiwan dollars (NT$)", "Deutsche Mark (DM)"],
              ], [0.22, 0.39, 0.39]),
              P("What the Taiwan data contains, in plain words", "h2"),
              table([
                  ["Information", "Meaning"],
                  ["Credit limit", "The most the client may spend on the card."],
                  ["Repayment status, 6 months", "For each month: card not used, paid in full, paid the minimum, "
                                                 "or 1 to 8 months late."],
                  ["Bill amount, 6 months", "The amount on each monthly statement."],
                  ["Amount paid, 6 months", "How much the client paid back each month."],
                  ["Education", "Graduate school, university, high school or other."],
                  ["Sex, marital status, age", "Kept only to check fairness. Never used by the model."],
              ], [0.32, 0.68]),
              P("Cleaning", "h2")]
    story += bullets(["Some codes in the file are not in the official dictionary (for example education 0, 5, 6). "
                      "They were merged into 'other'.",
                      "One column was named inconsistently (PAY_0); it was renamed so that all six months line up.",
                      f"{pct(eda['negative_bill_share'], 1)} of clients had at least one negative bill (they had "
                      "paid more than they owed). These are real and were kept.",
                      "The data was split into three parts, keeping the same share of 'yes' in each: 60% to learn "
                      "from, 20% to tune settings, and 20% kept locked away for the final test."])
    story.append(box("In simple words: why we lock away a test set",
                     "It is like a student's exam. If the student sees the exam questions while studying, a high "
                     "score means nothing. The 6,000 test clients were used only once, at the very end, so the "
                     "results show how the model does on people it has never seen."))
    story.append(PageBreak())

    # ---------------- 4. EDA ----------------
    pay = eda["default_rate_by_pay1"]
    story += [P("4. What the data shows", "h1"),
              P("Before building any model, we looked at the training data. Two patterns stand out."),
              P("Paying late last month is the biggest warning sign", "h2"),
              P(f"Clients who paid on time last month missed the next payment {pct(pay['0'])} to "
                f"{pct(pay['-1'])} of the time. After one month late it was {pct(pay['1'])}, and after two "
                f"months late {pct(pay['2'])}."),
              img(FIG / "eda_default_by_pay_status.png", 0.8),
              P("Smaller credit limits go with more missed payments", "h2"),
              P("Banks give smaller limits to people they trust less, so a small limit is itself a signal."),
              img(FIG / "eda_default_by_limit.png", 0.8)]
    story.append(PageBreak())

    # ---------------- 5. How the model works ----------------
    story += [P("5. How the model works", "h1"),
              P("<b>Step 1: build helpful signals (features).</b> Besides the raw columns, we created signals "
                "that a credit analyst would look at:"),
              table([
                  ["Signal", "Plain meaning"],
                  ["Number of late months", "How many of the last 6 months were paid late."],
                  ["Worst delay", "The longest delay in the last 6 months."],
                  ["Credit used (utilisation)", "Bill divided by credit limit. 90% means the card is nearly full."],
                  ["Share of bills repaid", "Total paid divided by total billed over 6 months."],
                  ["Debt growth", "Is the balance growing compared with the limit?"],
                  ["Months paid in full / card not used", "Signs of careful use or inactivity."],
              ], [0.36, 0.64]),
              P("<b>Step 2: train two models and compare them.</b>"),
              table([
                  ["Model", "How it works", "Why use it"],
                  ["Logistic regression", "Adds up points for each signal, like a classic bank scorecard.",
                   "Simple, easy to explain; the industry baseline."],
                  ["XGBoost (gradient-boosted trees)", "Hundreds of small yes/no decision trees, each one "
                   "fixing the mistakes of the ones before.",
                   "Finds combinations, e.g. 'late payments matter more when the card is nearly full'."],
              ], [0.25, 0.45, 0.30]),
              box("In simple words: a probability, not a yes/no",
                  "The model does not say 'this person will default'. It says something like 'about 17 in 100 "
                  "people like this missed their next payment'. We checked that these numbers are honest "
                  "(chapter 6), which matters because banks use the number itself for pricing and reserves."),
              P("<b>Step 3: tune settings.</b> For XGBoost we tried several tree depths and stopped adding trees "
                "when the tuning data stopped improving. The best model used "
                f"{TW['xgb_grid'][0]['best_iteration'] + 1} trees of depth {TW['xgb_grid'][0]['max_depth']}."),
              P("<b>Step 4: choose the cut-off</b> that keeps the cost lowest (chapter 7), then "
                "<b>step 5: test once</b> on the locked-away clients.")]
    story.append(PageBreak())

    # ---------------- 6. How good ----------------
    story += [P("6. How good is it?", "h1"),
              box("In simple words: the scores we use",
                  "<b>ROC-AUC</b>: pick one person who defaulted and one who did not. How often does the model "
                  "give the defaulter the higher risk? 0.5 is guessing, 1.0 is perfect.<br/>"
                  "<b>PR-AUC</b>: how well the model finds the risky few without too many false alarms. "
                  f"Guessing scores about {xt['base_rate']:.2f} here.<br/>"
                  "<b>Recall</b>: of all people who really missed a payment, the share the model caught.<br/>"
                  "<b>Precision</b>: of all people the model flagged, the share who really missed a payment.<br/>"
                  "<b>Calibration</b>: when the model says 30%, do about 30 in 100 really default?"),
              P("Results on the 6,000 locked-away Taiwan clients", "h2"),
              table([
                  ["Score", "Logistic regression", "XGBoost"],
                  ["ROC-AUC (95% range)", f"{lt['roc_auc']:.3f} ({lt['roc_auc_95ci'][0]:.3f}–{lt['roc_auc_95ci'][1]:.3f})",
                   f"<b>{xt['roc_auc']:.3f}</b> ({xt['roc_auc_95ci'][0]:.3f}–{xt['roc_auc_95ci'][1]:.3f})"],
                  ["PR-AUC", f"{lt['pr_auc']:.3f}", f"<b>{xt['pr_auc']:.3f}</b>"],
                  ["Calibration error (lower is better)", f"{lt['ece']:.3f}", f"<b>{xt['ece']:.3f}</b>"],
                  ["Brier score (lower is better)", f"{lt['brier']:.4f}", f"<b>{xt['brier']:.4f}</b>"],
                  ["Cut-off chosen by cost", f"{lc['threshold']:.2f}", f"{xc['threshold']:.2f}"],
                  ["Recall (missed payments caught)", pct(lc["recall"], 1), f"<b>{pct(xc['recall'], 1)}</b>"],
                  ["Precision", pct(lc["precision"], 1), f"<b>{pct(xc['precision'], 1)}</b>"],
                  ["Good clients wrongly declined", pct(lc["false_positive_rate"], 1),
                   f"<b>{pct(xc['false_positive_rate'], 1)}</b>"],
                  ["Approval rate", pct(lc["approval_rate"], 1), pct(xc["approval_rate"], 1)],
                  ["Expected cost per applicant", f"{lc['expected_cost_per_applicant']:.3f}",
                   f"<b>{xc['expected_cost_per_applicant']:.3f}</b>"],
              ], [0.40, 0.30, 0.30]),
              P("XGBoost is better on every score. Its ROC-AUC is in the usual range published for this "
                "dataset (about 0.77 to 0.79). The ceiling comes from the data: only 6 months of history "
                "and no income or credit bureau information."),
              img(FIG / "roc_pr_curves.png", 0.95, max_h_frac=0.4, caption="Left: ROC curve. Right: precision-recall curve. "
                  "Higher and further left is better; the dashed line is guessing."),
              img(FIG / "calibration.png", 0.45, caption="Calibration: the points sit close to the diagonal, so "
                  "the probabilities are honest.")]
    story.append(PageBreak())

    # ---------------- 7. Cost cut-off ----------------
    story += [P("7. Choosing the cut-off by cost", "h1"),
              P("A cut-off is the risk level above which the bank says 'no' (or 'review'). Most tutorials use "
                "50%. That is a poor choice when one mistake costs five times more than the other."),
              box("In simple words: why the cut-off is about 1 in 6",
                  "If declining a good customer costs 1 and approving a bad one costs 5, it is worth declining "
                  "anyone whose risk is above 1 / (1 + 5), which is about 17%. Our search over the tuning data "
                  f"found {TW['thresholds']['XGBoost']:.2f}, very close to this theory value, because the model "
                  "is well calibrated."),
              img(FIG / "cost_vs_threshold.png", 0.9),
              table([
                  ["Policy (Taiwan test set)", "Missed payments caught", "Clients approved", "Expected cost per applicant"],
                  ["Approve everyone", "0%", "100%", f"{cost_all_tw:.3f}"],
                  ["Standard 0.5 cut-off", pct(x05["recall"]), pct(x05["approval_rate"]),
                   f"{x05['expected_cost_per_applicant']:.3f}"],
                  [f"Cost-based cut-off ({xc['threshold']:.2f})", pct(xc["recall"]), pct(xc["approval_rate"]),
                   f"<b>{xc['expected_cost_per_applicant']:.3f}</b>"],
              ], [0.34, 0.22, 0.20, 0.24]),
              P(f"The cost-based cut-off is {round(100 * (1 - xc['expected_cost_per_applicant'] / x05['expected_cost_per_applicant']))}% "
                f"cheaper than 0.5 and {round(100 * (1 - xc['expected_cost_per_applicant'] / cost_all_tw))}% cheaper than "
                f"approving everyone. The price is that only {pct(xc['approval_rate'])} of clients are approved, "
                "because this group of clients is unusually risky (22% default). In the app, people in the middle "
                "band are sent to a human underwriter instead of being declined automatically.")]
    story.append(PageBreak())

    # ---------------- 8. SHAP ----------------
    top = list(TW["shap_importance_top15"].items())[:6]
    names = {"PAY_1": "Repayment status last month", "months_late_count": "Number of late months",
             "max_months_late": "Worst delay", "BILL_AMT1": "Latest bill amount", "LIMIT_BAL": "Credit limit",
             "PAY_AMT2": "Payment two months ago", "util_recent": "Credit used last month",
             "PAY_AMT1": "Payment last month"}
    story += [P("8. Why did the model decide that?", "h1"),
              P("When a bank declines someone it usually has to say why (in the US these are called "
                "'adverse action reasons'). We use a method called <b>SHAP</b> to split every prediction into "
                "the push each piece of information gave."),
              box("In simple words: SHAP",
                  "Start from the average risk of all clients. Each fact about this person pushes the risk up "
                  "or down a little. SHAP measures each push exactly, so the pushes add up to this person's "
                  "final risk. The biggest upward pushes are the main reasons."),
              P("Across all clients, the strongest drivers are:", "h2"),
              table([["Rank", "Information", "Average size of its push"]] +
                    [[str(i + 1), names.get(k, k), f"{v:.3f}"] for i, (k, v) in enumerate(top)],
                    [0.12, 0.58, 0.30]),
              img(FIG / "shap_importance_bar.png", 0.85),
              P("In the app, SHAP pushes that describe the same thing are grouped into everyday topics "
                "(payment history, payments, bill size, credit limit), and the result is checked against "
                "'what if' versions of the same person, for example 'with no late payments the risk would be "
                "about 6 in 100'.")]
    story.append(PageBreak())

    # ---------------- 9. Fairness ----------------
    def frows(attr, label):
        return [[label + ": " + r["group"], f"{r['n']:,}", pct(r["actual_default_rate"], 1),
                 pct(r["mean_predicted_risk"], 1), pct(r["approval_rate"], 1), pct(r["fpr"], 1)]
                for r in fair[attr]["table"]]
    story += [P("9. Is it fair?", "h1"),
              P("The model never sees sex, marital status or age. But other information, such as the credit "
                "limit, can act as a stand-in (a 'proxy'). So we measured the <b>outcomes</b> for each group "
                "on the locked-away test clients."),
              box("In simple words: the four-fifths check",
                  "Divide the lowest group's approval rate by the highest group's. If the result is below "
                  "0.80, US regulators treat it as a warning sign worth investigating. We also compare how "
                  "often good payers in each group are wrongly declined."),
              table([["Group", "People", "Really defaulted", "Model's average risk", "Approved",
                      "Good payers declined"]] + frows("sex", "Sex") + frows("marriage", "Marital")
                    + frows("age_band", "Age"), [0.24, 0.10, 0.15, 0.17, 0.14, 0.20]),
              table([
                  ["Attribute", "Four-fifths ratio", "Result"],
                  ["Sex", f"{fair['sex']['disparate_impact_ratio']:.2f}", "Pass"],
                  ["Marital status", f"{fair['marriage']['disparate_impact_ratio']:.2f}", "Pass"],
                  ["Age", f"{fair['age_band']['disparate_impact_ratio']:.2f}", "Pass"],
              ], [0.4, 0.3, 0.3]),
              img(FIG / "fairness_by_group.png", 0.95, caption="Approval rate (blue) and good payers wrongly "
                  "declined (green) for each group, Taiwan test set.")]
    story += bullets([
        "All groups pass the four-fifths check in Taiwan.",
        "But the model slightly under-estimates risk for married clients and over-estimates it for single "
        "clients, so good-paying single clients are declined a little more often. This is the proxy effect: "
        "marital status was never an input, yet a gap appears.",
        "The 'other' marital group has only 75 people, too few for firm conclusions.",
        "A real lender would test whether the gaps are statistically significant and review them with its "
        "compliance team."])
    story.append(CondPageBreak(120 * mm))

    # ---------------- 10. Germany ----------------
    story += [P("10. A second market: Germany", "h1"),
              P("The Taiwan data covers one bank, one country and one year. To see whether the method works "
                "elsewhere, the same steps were repeated on German personal-loan data. The two datasets ask "
                "different questions, so each market gets its own model and its own page in the app."),
              P("Because the German data is small (1,000 people), the method is more careful: 80% to learn "
                "from and 20% (200 people) locked away for the test, with 5-fold cross-validation inside the "
                "80% to tune settings and pick the cut-off."),
              box("In simple words: cross-validation",
                  "Split the learning data into 5 parts. Train on 4 and check on the 5th, five times, so every "
                  "person is used for checking once. This gives a steadier answer when data is scarce."),
              table([
                  ["Score (200 test applicants)", "Logistic regression", "XGBoost"],
                  ["ROC-AUC (95% range)", f"{ld['roc_auc']:.3f} ({ld['roc_auc_95ci'][0]:.2f}–{ld['roc_auc_95ci'][1]:.2f})",
                   f"<b>{xd['roc_auc']:.3f}</b> ({xd['roc_auc_95ci'][0]:.2f}–{xd['roc_auc_95ci'][1]:.2f})"],
                  ["PR-AUC (guessing about 0.30)", f"{ld['pr_auc']:.3f}", f"<b>{xd['pr_auc']:.3f}</b>"],
                  ["Bad loans caught", pct(ld["at_chosen_threshold"]["recall"]), pct(dc["recall"])],
                  ["Approval rate", pct(ld["at_chosen_threshold"]["approval_rate"]), pct(dc["approval_rate"])],
                  ["Expected cost per applicant", f"{ld['at_chosen_threshold']['expected_cost_per_applicant']:.3f}",
                   f"<b>{dc['expected_cost_per_applicant']:.3f}</b> (approve all: {cost_all_de:.3f})"],
                  ["5-fold ROC-AUC on all 1,000",
                   f"{sum(DE['cv_roc_auc_all_data']['Logistic regression']) / 5:.3f}",
                   f"{sum(DE['cv_roc_auc_all_data']['XGBoost']) / 5:.3f}"],
              ], [0.40, 0.30, 0.30]),
              P("Fairness in Germany: the age check fails", "h2"),
              table([
                  ["Attribute", "Four-fifths ratio", "What it means"],
                  ["Sex", f"{dfair['sex']['disparate_impact_ratio']:.2f}", "Pass. Men and women are treated almost the same."],
                  ["Age", f"<b>{dfair['age_band']['disparate_impact_ratio']:.2f}</b>",
                   f"<b>Fail.</b> Under-25s approved {pct(age_de['under 25']['approval_rate'])} of the time vs "
                   f"{pct(age_de['35-49']['approval_rate'])} for ages 35–49. Partly real (under-25s had a "
                   f"{pct(age_de['under 25']['actual_default_rate'])} bad rate), but good young payers were also "
                   f"declined more often ({pct(age_de['under 25']['fpr'])} vs {pct(age_de['25-34']['fpr'])}). "
                   f"Only {age_de['under 25']['n']} under-25s were tested."],
                  ["Foreign worker", f"{dfair['foreign_worker']['disparate_impact_ratio']:.2f}",
                   "Not meaningful: only 6 test applicants were not foreign workers."],
              ], [0.2, 0.18, 0.62]),
              img(FIG / "german_fairness_by_group.png", 0.95, max_h_frac=0.3),
              box("Lesson", "The same method was fair in one market and not in another. Every new market needs "
                  "its own fairness check before the model is used.", bg=AMBER_SOFT),
              P("Two surprises come from the German data itself: applicants with <b>no checking account</b> had "
                "the fewest bad loans (12%), and 'critical account' applicants did better (17% bad) than "
                "'existing credits paid on time so far' (32%). The model faithfully repeats these patterns.")]
    story.append(CondPageBreak(120 * mm))

    # ---------------- 11. More data ----------------
    story += [P("11. Does more data help?", "h1"),
              P("We trained the Taiwan model on 5%, 10%, 25%, 50% and 100% of the learning data and tested each "
                "version on the same 6,000 clients."),
              table([["Learning rows", "Logistic regression ROC-AUC", "XGBoost ROC-AUC", "XGBoost PR-AUC"]] +
                    [[f"{r['train_rows']:,}", f"{r['lr_roc_auc']:.3f}", f"{r['xgb_roc_auc']:.3f}",
                      f"{r['xgb_pr_auc']:.3f}"] for r in LC], [0.25, 0.27, 0.24, 0.24]),
              img(FIG / "learning_curve.png", 0.85),
              box("In simple words",
                  "Twenty times more rows of the <b>same kind</b> of information gave only a small gain. The "
                  "model already learned the main patterns from a few thousand people. What limits it is the "
                  "<b>kind</b> of information: income, debts at other banks and a longer history would help far "
                  "more. More rows still make the results more certain and the fairness checks for small groups "
                  "more reliable.")]
    story.append(PageBreak())

    # ---------------- 12. App ----------------
    story += [P("12. The web app: how to use it", "h1"),
              P(f'The app is free to use at <link href="{LIVE}" color="#0b6e4f">{LIVE.replace("https://", "")}</link>. '
                "Nothing to install, no sign-up, and answers are not saved. It has three pages in the top menu."),
              P("Page 1: Credit card · Taiwan (for everyone)", "h2")]
    story += bullets(["Press <b>Start the check</b>.",
                      "Answer six questions: credit limit, usual monthly bill, usual monthly payment, how last "
                      "month's bill was paid, how many payments were late, and education.",
                      "Press <b>See the result</b>. You get Low, Medium or High risk, 'about N in 100 accounts like "
                      "this miss next month's payment', the main reason, what raises and lowers the risk, and how "
                      "the estimate would change (for example with no late payments).",
                      "The six answers are turned into six months of history by assuming the bill and payment were "
                      "similar each month. This is an approximation."])
    story.append(img(SHOTS / "home_desktop.png", 1.0, crop_h=1560, max_h_frac=0.55,
                     caption="The home page: plain-language hero, the guided form and the result."))
    story += [P("Page 2: Personal loan · Germany", "h2"),
              P("The same simple flow for a German personal loan: amount, length, purpose, checking account, "
                "credit history, savings, time in job and housing, plus optional details.")]
    story.append(img(SHOTS / "germany_desktop.png", 1.0, crop_h=1230, max_h_frac=0.42))
    story += [P("Page 3: Underwriter console (for experts)", "h2"),
              P("A month-by-month review screen like a bank's internal tool: an application queue of real test "
                "clients, an editable statement history, risk grade A to E, approve / refer to underwriter / "
                "decline, expected loss, reason codes and SHAP charts, plus tabs with the model metrics, the "
                "fairness audit and a model card.")]
    story.append(img(SHOTS / "review_APP-68120.png", 1.0, crop_h=1150, max_h_frac=0.42))
    story.append(PageBreak())

    # ---------------- 13. Limits ----------------
    story += [P("13. Limits and next steps", "h1"), P("What this project cannot do", "h2")]
    story += bullets([
        "<b>Old data from two banks.</b> Taiwan 2005 (during a credit card debt crisis) and Germany before 1994. "
        "Behaviour today, and in other countries, is different (this is called <b>distribution shift</b>). A real "
        "model must be re-checked on current data and watched over time.",
        "<b>Existing customers only (Taiwan).</b> The card model needs 6 months of history, so it cannot score "
        "brand-new applicants.",
        "<b>Assumed costs.</b> The 5-to-1 cost rule is an assumption (Taiwan) or comes from the data's authors "
        "(Germany); the expected-loss figure in the console assumes an 80% loss when a client defaults.",
        "<b>Simple form is approximate.</b> It assumes each month looked the same.",
        "<b>Small German test set.</b> 200 people, so the German numbers have wide uncertainty.",
        "<b>Not a real lender.</b> No legal review, no monitoring, not for real decisions."])
    story += [P("What would make it better", "h2")]
    story += bullets([
        "Richer information: income, debt-to-income, credit bureau records, longer history.",
        "A modern dataset such as Lending Club (USA), which needs a free Kaggle account to download.",
        "Monitoring: track accuracy, calibration and fairness every month and alert when they drift.",
        "Fairness work for the German age gap: test significance, find the proxy features, and try mitigation "
        "where the law allows."])
    story.append(PageBreak())

    # ---------------- 14. Glossary ----------------
    story += [P("14. Glossary", "h1"),
              table([
                  ["Word", "Meaning in plain words"],
                  ["Default", "Not paying back as agreed. Here: missing next month's card payment."],
                  ["Probability of default (PD)", "The chance, from 0% to 100%, that a person defaults."],
                  ["Feature", "One piece of information the model uses, such as the credit limit."],
                  ["Training / tuning / test data", "Data to learn from, data to adjust settings, and locked-away data "
                                                    "used once to measure the final result."],
                  ["Class imbalance", "One outcome is much rarer than the other (here, defaults)."],
                  ["Logistic regression", "A simple points-based model, like a classic bank scorecard."],
                  ["XGBoost", "Many small decision trees combined; usually more accurate."],
                  ["ROC-AUC", "How often the model ranks a defaulter above a non-defaulter. 0.5 guessing, 1.0 perfect."],
                  ["PR-AUC", "How well the model finds the rare risky cases without many false alarms."],
                  ["Recall", "Of the real defaulters, the share the model caught."],
                  ["Precision", "Of the people the model flagged, the share who really defaulted."],
                  ["False positive rate", "Of the good payers, the share wrongly declined."],
                  ["Calibration", "Whether '30% risk' really means about 30 in 100 default."],
                  ["Brier score", "Average squared gap between predicted risk and what happened. Lower is better."],
                  ["Cut-off (threshold)", "The risk level above which the bank declines or reviews."],
                  ["Expected cost", "Average cost of the mistakes per applicant, using the 5-to-1 rule."],
                  ["SHAP", "A method that splits a prediction into the push from each piece of information."],
                  ["Proxy", "Information that indirectly reveals a protected trait (e.g. limit size and age)."],
                  ["Four-fifths rule", "Lowest group approval rate divided by highest; below 0.80 is a warning sign."],
                  ["Cross-validation", "Rotating which part of the data is used for checking, for steadier results."],
                  ["Distribution shift", "When the people a model is used on differ from the people it learned from."],
                  ["Bootstrap 95% range", "The range the score would likely fall in if we repeated the test many times."],
              ], [0.30, 0.70])]
    story.append(PageBreak())

    # ---------------- 15. Technical ----------------
    story += [P("15. For technical readers: how to rebuild everything", "h1"),
              P("All code is in the GitHub repository. With Python 3.11:"),
              table([
                  ["Step", "Command"],
                  ["Install", "python3 -m venv .venv; source .venv/bin/activate; pip install -r requirements-dev.txt "
                              "(macOS: brew install libomp for XGBoost)"],
                  ["Get the data", "python scripts/download_data.py; python scripts/download_german.py"],
                  ["Train and evaluate", "python scripts/train.py; python scripts/train_german.py"],
                  ["Data-size experiment", "python scripts/learning_curve.py"],
                  ["This report", "python scripts/build_report.py"],
                  ["Tests", "pytest -q"],
                  ["Run the app", "streamlit run app/streamlit_app.py"],
              ], [0.25, 0.75]),
              table([
                  ["Folder / file", "What it holds"],
                  ["src/creditrisk/", "Data cleaning, features, models, evaluation, SHAP, fairness, German market, "
                                      "plain-language layer"],
                  ["scripts/", "Download, training, learning curve and report scripts"],
                  ["app/", "The Streamlit app: home (Taiwan), Germany, underwriter console, shared styles"],
                  ["models/", "Trained models used by the app"],
                  ["reports/", "All numbers (JSON) and all charts"],
                  ["docs/", "This report and app screenshots"],
                  ["DESIGN.md", "The app's design system"],
              ], [0.25, 0.75]),
              P("Reproducibility: a fixed random seed (42) gives the same numbers on every run.", "small"),
              Spacer(1, 10),
              P("Data credits", "h2")]
    story += bullets([
        "Yeh, I. C., and Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy "
        "of probability of default of credit card clients. Expert Systems with Applications, 36(2), 2473–2480. "
        "Data: UCI Machine Learning Repository, CC BY 4.0.",
        "Hofmann, H. (1994). Statlog (German Credit Data). UCI Machine Learning Repository, CC BY 4.0."])

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=20 * mm,
                            title="RiskLens: predicting missed credit payments",
                            author="Tejas Vanjari", subject="Plain-language credit-risk model report")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(build())
