# RiskLens: Credit Default Risk Model

Predict which borrowers will **miss a payment**, choose a decision threshold by
**business cost**, explain each decision with **SHAP**, and **audit the model for
bias**, on two markets: credit cards in **Taiwan** (30,000 clients) and personal
loans in **Germany** (1,000 applicants). It includes a Streamlit web app that anyone
can use.

**📄 Plain-language report (PDF, 20 pages): [docs/RiskLens_Report.pdf](docs/RiskLens_Report.pdf)**.
Every result in simple words, with a glossary, for non-technical readers.

<a href="https://credit-risk-model07.streamlit.app"><img alt="Open the live web app" src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" height="32"></a>

**👉 Try it now: [credit-risk-model07.streamlit.app](https://credit-risk-model07.streamlit.app)**. Nothing to install: answer six simple questions and see Low / Medium / High risk, the main reason, and what would change the result.

**Code:** <https://github.com/vanjaritejas/credit-risk-model>

### The app: RiskLens

The app has three pages (RiskLens is a fictional demo brand):

1. **Credit card · Taiwan** (home), for anyone. Answer six plain questions (credit limit, usual bill, usual
   payment, how last month's bill was paid, number of late payments, education). The app shows
   **Low / Medium / High risk** as "about N in 100 accounts like this miss next month's payment",
   gives one main reason, lists what raises and lowers the risk, and shows how the estimate would
   change (for example, with no late payments). The hero animation shows the flow in 9 seconds.
   Technical detail is kept in an optional "How it works" section.
2. **Personal loan · Germany**: the same simple check on a second market (see section 8).
3. **Underwriter console**, for experts. A month-by-month review with risk grades A–E,
   approve / refer / decline, reason codes, SHAP charts, model metrics and the fairness audit.
   A link like `/console?case=APP-68120` opens one case directly.

![RiskLens home page](docs/screenshots/home_desktop.png)

<details><summary>Mobile, hero animation frames and the underwriter console</summary>

![mobile](docs/screenshots/home_mobile.png)
![hero animation frames](docs/screenshots/hero_animation_frames.png)

| Approve (grade A, 3.0%) | Decline (grade E, 80.0%) |
|---|---|
| ![approve case](docs/screenshots/review_APP-174865.png) | ![decline case](docs/screenshots/review_APP-68120.png) |

</details>

The simple form turns six answers into the model's 6-month history by assuming the bill and payment
were similar each month (`src/creditrisk/simple.py`). Design decisions are in [DESIGN.md](DESIGN.md).

> Educational / portfolio project. It is not financial advice and not a real
> lending system.

---

## 1. The business problem

Banks and card issuers lose money when a borrower stops paying (a **default**).
Before giving or raising a credit line, a lender estimates the
**probability of default (PD)** for each client. PD models are used to:

* **approve or decline** applications and credit-limit increases,
* **price** loans (riskier clients pay a higher rate),
* set aside **capital and loss reserves** (Basel II/III, IFRS 9 expected credit loss).

This project builds a PD model for credit card clients. Every month it answers
one question: *"How likely is this client to default next month?"*

### The two kinds of mistakes cost different amounts

| Mistake | What happens | Cost to the bank |
|---|---|---|
| **False negative**: we approve a client who then defaults | The bank loses much of the money it lent | **High** |
| **False positive**: we decline a client who would have paid | The bank loses the interest and fees it could have earned, and the customer has a bad experience | **Lower** |

We assume a missed default costs **5×** as much as a wrongly declined good
client (`COST_FN = 5`, `COST_FP = 1` in [`src/creditrisk/config.py`](src/creditrisk/config.py)).
This ratio is an assumption. A real bank would compute it from its loss given
default and its profit margins. You can change it in the config file or with a
slider in the app.

### Class imbalance

Only **22.1%** of clients default (6,636 of 30,000). A model that approves
everyone is 78% "accurate" and catches zero defaults, so accuracy is the wrong
metric. We use ROC-AUC, PR-AUC, calibration, recall at a chosen threshold, and
expected cost.

![class balance](reports/figures/eda_class_balance.png)

---

## 2. Data

**UCI Machine Learning Repository: "Default of Credit Card Clients"**
(Yeh & Lien, 2009). License **CC BY 4.0**. Free download, no login needed.
<https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>

* 30,000 credit card clients of a bank in Taiwan, April to September 2005
* Target: `default payment next month` (1 = default)
* 23 inputs: credit limit, sex, education, marital status, age, plus for
  each of the last 6 months the **repayment status**, the **bill amount** and
  the **amount paid**. Amounts are in New Taiwan dollars (NT$).

`python scripts/download_data.py` downloads the zip, converts the Excel file to
`data/raw/default_credit_card_clients.csv`, and checks that it has 30,000 rows.

**Data cleaning** ([`data.py`](src/creditrisk/data.py)):
* `PAY_0` is renamed to `PAY_1`, so the status, bill and payment columns all use months 1–6.
* `EDUCATION` codes 0, 5 and 6 and `MARRIAGE` code 0 are not in the data
  dictionary, so they are merged into "other".
* The split is stratified: **60% train / 20% validation / 20% test**. The
  test set is used **once**, for the final numbers.

---

## 3. Exploratory analysis (training split only)

| Finding | Number |
|---|---|
| Default rate if the client paid on time last month | 12–17% |
| Default rate if 1 month late | 34% |
| Default rate if 2 months late | **70%** |
| Default rate, lowest credit-limit group (≤ 50k) | 32% |
| Default rate, highest credit-limit group (> 270k) | 13% |
| Clients with at least one negative bill (credit balance) | 6.6% |

Recent repayment behaviour is by far the strongest signal.

![default by pay status](reports/figures/eda_default_by_pay_status.png)
![default by limit](reports/figures/eda_default_by_limit.png)

---

## 4. Features

[`features.py`](src/creditrisk/features.py) uses the same function for training
and for the app, so a single applicant is processed exactly like the training
data.

| Feature | Meaning |
|---|---|
| `months_late_count`, `max_months_late` | How often and how badly the client was late (last 6 months) |
| `months_paid_full`, `months_no_use` | Good behaviour and inactivity |
| `util_recent`, `util_avg_6m`, `util_max_6m` | Credit utilisation = bill ÷ limit |
| `pay_to_bill_ratio_6m` | Share of the billed amount that was repaid |
| `bill_growth` | Is the debt growing compared with the limit? |
| `pay_recent_to_limit` | Size of the latest payment compared with the limit |

**Sex, marital status and age are not model inputs.** US fair-lending law
(ECOA / Regulation B) forbids using sex and marital status in credit
decisions, and it restricts the use of age. We keep these columns only to
**audit** the model (section 7).

---

## 5. Models and results

* **Baseline: logistic regression.** It is the classic bank scorecard model.
  Money columns get a log transform and education is one-hot encoded.
* **XGBoost:** a small grid search over depth and minimum child weight, with
  early stopping on the validation set. It uses 140 trees of depth 5.
* Neither model uses class weights, so the probabilities stay **calibrated**.
  The class imbalance is handled by the decision threshold instead.

### Test-set results (6,000 clients, never used for training or tuning)

| Metric | Logistic regression | **XGBoost** |
|---|---|---|
| ROC-AUC (95% bootstrap CI) | 0.749 (0.733–0.765) | **0.782 (0.768–0.797)** |
| PR-AUC (random = 0.22) | 0.503 (0.472–0.533) | **0.560 (0.531–0.588)** |
| Brier score (lower is better) | 0.1424 | **0.1344** |
| Expected calibration error | 0.017 | **0.014** |
| Threshold chosen by cost (on validation) | 0.14 | 0.16 |
| **Recall** at that threshold (defaults caught) | 73.2% | **75.0%** |
| Precision at that threshold | 34.8% | **36.6%** |
| Good clients wrongly declined (FPR) | 39.0% | **36.8%** |
| Approval rate | 53.4% | 54.8% |
| **Expected cost per applicant** | 0.600 | **0.563** |

These numbers are similar to published results on this dataset (ROC-AUC is
usually 0.77–0.79). The ceiling is limited by the data: there are only 6
months of history and no income or credit bureau data.

![ROC and PR](reports/figures/roc_pr_curves.png)

### Calibration: can we trust the probabilities?

Both models are well calibrated: when XGBoost says "30%", about 30% of those
clients really default. This matters because banks use the PD number itself
for pricing and loss reserves, not only the ranking.

![calibration](reports/figures/calibration.png)

### Choosing the threshold by cost

The standard 0.5 threshold is a bad choice here. We pick the threshold that
gives the **lowest expected cost** on the validation set:

* Theory says that with calibrated probabilities the best threshold is
  `COST_FP / (COST_FP + COST_FN) = 1/6 ≈ 0.167`. The search found **0.16**,
  which agrees with the theory because the model is calibrated.
* At 0.5, XGBoost catches only **35%** of defaults, at a cost of 0.754 per applicant.
* At 0.16 it catches **75%** of defaults, at a cost of **0.563** per applicant.
  That is **25% cheaper** than using 0.5 and **49% cheaper** than approving
  everyone (1.106).

![cost curve](reports/figures/cost_vs_threshold.png)

Why does the model decline 45% of clients? This dataset has a very high
default rate (22%), and we assumed that missing a default is 5× worse than
losing a good client. With a lower cost ratio or a lower-risk portfolio, the
approval rate goes up. Try it with the slider in the app.

---

## 6. Explainability (SHAP)

A lender must be able to say **why** it declined someone (in the US these are
called "adverse action reasons"). We use exact TreeSHAP values.

Top drivers of risk (mean |SHAP|): **latest repayment status (`PAY_1`)**,
**number of late months**, **worst delay**, latest bill amount, and credit limit.
Lower limits and smaller recent payments raise the risk. Higher utilisation
also raises it.

![shap bar](reports/figures/shap_importance_bar.png)
![shap beeswarm](reports/figures/shap_beeswarm.png)

The app shows the SHAP reasons for each applicant it scores.

---

## 7. Fairness check

The model does not use sex, marital status or age. But other features (for
example credit limit) can act as **proxies**, so we check the outcomes for
each group on the test set at the chosen threshold.

| Group | n | Actual default rate | Mean predicted risk | Approval rate | FPR (good payers declined) | TPR (defaults caught) |
|---|---|---|---|---|---|---|
| Female | 3,598 | 21.3% | 21.6% | 55.9% | 36.0% | 73.9% |
| Male | 2,402 | 23.4% | 22.7% | 53.0% | 38.1% | 76.5% |
| Married | 2,767 | 24.1% | 22.0% | 56.3% | 34.2% | 73.7% |
| Single | 3,158 | 20.5% | 22.1% | 53.5% | 38.8% | 76.4% |
| Other (marital) | 75 | 16.0% | 22.4% | 49.3% | 46.0% | 75.0% |
| Age 21–29 | 1,912 | 22.3% | 23.6% | 50.8% | 40.8% | 78.2% |
| Age 30–39 | 2,198 | 20.6% | 20.5% | 58.2% | 33.7% | 72.8% |
| Age 40–49 | 1,341 | 23.3% | 21.8% | 55.8% | 35.2% | 74.0% |
| Age 50+ | 549 | 24.6% | 23.5% | 51.9% | 39.6% | 74.1% |

| Attribute | Disparate impact ratio (lowest ÷ highest approval rate) | FPR gap | TPR gap |
|---|---|---|---|
| Sex | **0.95** | 2.1 pts | 2.6 pts |
| Marital status | **0.88** | 11.9 pts | 2.7 pts |
| Age band | **0.87** | 7.1 pts | 5.4 pts |

What this shows:
* All disparate impact ratios are above the **0.80 "four-fifths rule"**, so
  there is no group with a strongly lower approval rate.
* **Sex:** the groups are close. Women default slightly less and are approved slightly more.
* **Marital status:** the model **under-predicts** risk for married clients
  (22.0% predicted vs 24.1% actual) and **over-predicts** it for single
  clients (22.1% vs 20.5%). So good-paying single clients are declined more
  often (FPR 38.8% vs 34.2%). This is the proxy effect: the model never sees
  marital status, but the gap still appears. The "other" group is too small
  (n = 75) to draw conclusions.
* **Age:** young clients (21–29) and clients aged 50+ get more false declines
  than clients aged 30–49.
* **Next steps a real lender would take:** test whether the gaps are
  statistically significant, find the proxy features, consider group-aware
  calibration or other mitigation where the law allows it, and review the
  results with compliance.

![fairness](reports/figures/fairness_by_group.png)

---

## 8. Second market: Germany (personal loans)

The Taiwan data covers one bank, one country and one year. To test the same method on a second
market, the project also trains a model on the **UCI Statlog German Credit** data
(Hofmann, 1994, CC BY 4.0, no login): 1,000 personal-loan applicants from a German bank, of whom
**30%** were labelled bad credit risks. Amounts are in Deutsche Mark (DM). The two datasets have
different questions, so each market has its own model and its own page in the app.

The method follows the same rules:
* Sex/marital status, age and "foreign worker" are **not** inputs; they are used only for the audit.
* The cost rule comes from the dataset's own cost matrix: approving a bad loan costs **5**, turning
  down a good one costs **1** (the same 5:1 as the Taiwan model).
* The data is small, so the split is 80/20. On the 800 training applicants, 5-fold cross-validation
  tunes XGBoost (depth 3, 300 trees) and chooses each cut-off from out-of-fold predictions. The
  200 test applicants are used once.

| Test set (200 applicants) | Logistic regression | **XGBoost** |
|---|---|---|
| ROC-AUC (95% bootstrap CI) | 0.783 (0.70–0.85) | **0.806 (0.73–0.88)** |
| PR-AUC (random = 0.30) | 0.617 | **0.699** |
| Brier score | 0.162 | **0.151** |
| Cut-off chosen by cost | 0.12 | 0.15 |
| Recall (bad loans caught) | 88% | 88% |
| Precision | 36% | **41%** |
| Approval rate | 26% | 36% |
| Expected cost per applicant (approve-all = 1.500) | 0.650 | **0.555** |

5-fold cross-validated ROC-AUC on all 1,000 applicants: 0.781 ± 0.023 (logistic) and
0.791 ± 0.025 (XGBoost), so the result is stable. The test CI is wide because the test set is small.

**Main drivers (SHAP):** checking-account balance, loan size per month, loan amount, loan length
and credit history. Two patterns come from the data and may look surprising: applicants with
**no checking account** had the fewest bad loans, and "critical account" applicants did better
than "existing credits paid on time". The model repeats what the 1990s data shows.

**Fairness (test set, XGBoost at its cut-off):**

| Attribute | Disparate impact ratio | Note |
|---|---|---|
| Sex | 0.96 | Close (approval 34% women vs 36% men) |
| Age band | **0.58** | **Fails the 0.80 rule.** Under-25s were approved 23% of the time vs 40% for ages 35–49. Part of this is real (under-25s had a 49% bad rate), but good young payers were also declined more often (FPR 65% vs about 50%). Only 39 under-25s are in the test set. |
| Foreign worker | 0.70 | Not meaningful: only 6 test applicants are not foreign workers. |

Lesson: the same pipeline can be fair on one market (Taiwan, all ratios above 0.80) and not on
another. A real lender would need to look at the age gap before using this model.

![Germany page](docs/screenshots/germany_desktop.png)
![German ROC and PR](reports/figures/german_roc_pr_curves.png)
![German fairness](reports/figures/german_fairness_by_group.png)

### Does more data help?

![learning curve](reports/figures/learning_curve.png)

Training on 5% to 100% of the Taiwan training rows and testing on the same 6,000 clients shows
small gains: XGBoost ROC-AUC 0.768 (900 rows) → 0.782 (18,000 rows). The limit is the kind of
information, not the number of rows.

---

## 9. Limitations

* Each model learned from **one bank**: Taiwan in 2005, during the 2005–2006
  credit card debt crisis, and Germany before 1994. Behaviour today, and in
  other markets, is different (this is **distribution shift**). A real model must
  be re-validated on current data and monitored over time.
* **More rows of the same data help only a little.** On the Taiwan model, 20×
  more training rows (900 → 18,000) raised test ROC-AUC only from 0.768 to
  0.782 (`scripts/learning_curve.py`). Richer information (income, credit bureau
  data, longer history) would matter more.
* The German test set is small (200 applicants), so its numbers are uncertain,
  and its age fairness check fails (section 8).
* This is a **behaviour score** for existing clients (it needs 6 months of
  history). It is not an application score for new clients.
* The 5:1 cost ratio is an assumption, not a measured number.
* The validation set is used both for early stopping and for choosing the
  threshold. The test set stays untouched, so the reported numbers are fair.

---

## 10. How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
# macOS only: XGBoost needs the OpenMP runtime
brew install libomp

python scripts/download_data.py      # ~5 MB, from UCI
python scripts/train.py              # ~10 s: trains, evaluates, writes reports/ and models/
python scripts/download_german.py    # second market, ~30 KB
python scripts/train_german.py       # ~30 s
python scripts/learning_curve.py     # does more data help? (~20 s)
python scripts/build_report.py       # rebuilds docs/RiskLens_Report.pdf
pytest -q                            # 12 tests
streamlit run app/streamlit_app.py   # open http://localhost:8501
```

The training run is reproducible: the fixed seed (42) gives the same numbers
every time.

### Deploy to Streamlit Community Cloud

**Live version: [credit-risk-model07.streamlit.app](https://credit-risk-model07.streamlit.app)** (free hosting; if nobody has used it for a while it can take about 30 seconds to wake up).

The trained models (`models/credit_risk_bundle.joblib` and
`models/german_bundle.joblib`) are committed, so the app does not need the raw
data. On share.streamlit.io choose this repo,
branch `main`, main file `app/streamlit_app.py`. It installs `requirements.txt`
automatically.

## Project structure

```
scripts/download_data.py   download + convert the UCI data
scripts/train.py           end-to-end pipeline
scripts/download_german.py second market: UCI German Credit
scripts/train_german.py    German model, evaluation, SHAP, fairness
scripts/learning_curve.py  accuracy vs amount of training data
scripts/build_report.py    builds the plain-language PDF report
src/creditrisk/
  config.py                paths, seed, costs, column lists
  data.py                  load, clean, split
  features.py              feature engineering (shared by training and the app)
  models.py                logistic regression + XGBoost
  evaluate.py              ROC/PR-AUC, calibration, cost, threshold choice, bootstrap CIs
  explain.py               SHAP
  fairness.py              group metrics, disparate impact
  simple.py                six plain answers -> model inputs, plain-language reasons, what-ifs
  german.py                German Credit: decoding, models, grouped SHAP, plain phrases
  eda.py, figures.py       charts
app/streamlit_app.py       entry point: top navigation between the two pages
app/home.py                simple risk check for non-technical users
app/germany.py             personal loan check (German model)
app/console.py             underwriter console (expert view)
app/ui.py                  shared styles and icons
reports/metrics.json       every number in this README
reports/figures/           every chart in this README
docs/RiskLens_Report.pdf   plain-language report for non-technical readers
tests/                     unit tests
```

## Reference

Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for
the predictive accuracy of probability of default of credit card clients.*
Expert Systems with Applications, 36(2), 2473–2480.

## Author

Tejas Prashant Vanjari, [github.com/vanjaritejas](https://github.com/vanjaritejas)
