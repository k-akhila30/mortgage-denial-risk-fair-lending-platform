# Mortgage Denial-Risk Triage Platform — with a Fair-Lending Audit

**Plain English first:** when a mortgage application arrives, this system estimates how
likely it is to be denied and routes it to the right human queue — standard underwriting,
an early document check, or a senior underwriter's second look — so curable files get
fixed early and doomed files get a fast, specific answer instead of a slow one. It
**never auto-denies anyone**. Race, ethnicity, sex, and age are never model inputs, but
the results are audited by group anyway, because "we didn't use the field" is not proof
of fairness.

Trained on Massachusetts HMDA 2024, tested on HMDA 2025 — a future year the model never
saw. This is the latest full-year public mortgage data available.

![Denial landscape](reports/figures/denial_landscape.svg)
![Calibration and capture](reports/figures/calibration_capture.svg)
![Fair-lending audit](reports/figures/fair_lending_audit.svg)

## Headline results (2025 test, 124,928 applications, 18.4% denied)

| Model | ROC-AUC | PR-AUC | Brier | F1 @ 0.5 |
|---|---|---|---|---|
| Logistic regression baseline | 0.830 | 0.656 | 0.100 | 0.588 |
| **LightGBM** | **0.883** | **0.760** | **0.080** | **0.675** |

Routing thresholds are set from 2024 validation quantiles (top ~10% senior, next ~20%
enhanced), then frozen before touching 2025:

| Route (2025) | Share of applications | Actual denial rate | Share of all denials |
|---|---|---|---|
| Senior underwriter second look | 8.9% | **92.1%** | 44.5% |
| Enhanced document check | 20.0% | 30.8% | 33.5% |
| Standard queue | 71.1% | 5.7% | 22.0% |

Reviewing the flagged 29% first puts **78% of all eventual denials** in front of a human
early. Reviewing the same volume at random would be expected to surface only ~29% of
them. (Unit-cost scenario for capacity planning in
`data/processed/routing_cost_scenario.json` — illustrative assumptions, not measured
savings.)

## What the analytics say (Massachusetts, in-scope book)

- **DTI is the cliff.** Denial rate is 8–11% for DTI bands up to 50%, then **56.4% at
  DTI 50%+**. Debt-to-income is also the primary stated denial reason for **43.3%** of
  denied applications, ahead of credit history (20.4%) and collateral (15.7%).
- **Purpose matters more than price.** Home-improvement loans are denied at 32.9% and
  cash-out refinances at 28.0%, vs 8.2% for home purchase.
- **The market is concentrated:** 502 lenders, top 10 = 39.9% of in-scope 2025 volume —
  so a triage policy at a few large lenders moves most of the state's applicant experience.
- **Calibration holds a year out:** mean predicted vs actual denial rate tracks closely
  across score deciles on 2025 (top decile: 89.6% predicted, 90.0% actual).

## Fair-lending audit (2025; protected fields are audit-only, never inputs)

| Group | n | Denial rate | Flagged for extra review | Denial ratio vs reference | Flag ratio vs reference |
|---|---|---|---|---|---|
| White | 85,752 | 16.2% | 27.5% | 1.00 | 1.00 |
| Black or African American | 8,481 | 31.6% | 43.1% | 1.95 | 1.57 |
| Asian | 9,260 | 17.5% | 21.0% | 1.08 | 0.77 |
| Hispanic or Latino | 11,079 | 26.9% | 39.0% | 1.61* | 1.44* |
| Female | 28,364 | 21.9% | 34.3% | 0.99† | 1.03† |
| Male | 38,194 | 22.0% | 33.3% | 1.00† | 1.00† |

\* vs Not Hispanic or Latino. † Female vs Male. Full table with TPR/FPR and per-group
calibration gaps: `data/processed/fair_lending_audit_2025.csv`.

Honest read: the model under-predicts denial for Black applicants (mean predicted 28.1%
vs 31.6% actual) while slightly over-predicting for White applicants — it has learned a
system whose outcomes are not fully explained by loan-structure fields (HMDA has no
credit score, a major unobserved driver). Flagging follows the historical denial pattern,
so extra review must be monitored to ensure it converts to approvals and cures, not just
extra burden. That monitoring loop is the point of shipping the audit with the model.

## Depth decisions worth defending

- **Leakage hunt:** post-decision fields (rate, costs, denial reasons) are excluded, and
  so is `preapproval` — a leakage check showed it is 0% denied in this slice by
  construction (denied preapprovals carry a different action code). A unit test guards
  the exclusion list.
- **Proxy exclusion:** census tract, tract minority share, and county are excluded as
  geographic proxies for race, even though they would likely add AUC.
- **Messy real inputs:** DTI arrives as `42`, `30%-<36%`, `>60%`, `Exempt`, or blank.
  It is parsed to midpoints with a was-range flag; missingness is a feature, never a
  silent zero. The API accepts the messy string form.
- **Abstention:** if income, DTI, or LTV/property value is missing, the API refuses to
  route on a guess and sends the file to `human_review_abstain`.
- **Auditability:** every API score is written to a SQLite audit log with its route.
- **Temporal validation:** train 2024 → test 2025. Random splits would flatter the model
  by leaking the same year's lender policies into both sides.

## Architecture

```
HMDA Data Browser API (MA, 2024+2025)
  -> scripts/download_data.py        (raw CSVs, not committed)
  -> mortgage_risk.features          (scope filter, messy-field parsing, leakage/proxy exclusion)
  -> mortgage_risk.pipeline          (logistic baseline vs LightGBM, routing eval,
                                      fair-lending audit, analytics, figures)
  -> models/ + data/processed/ + reports/
  -> mortgage_risk.api (FastAPI)     (POST /score, abstention, SQLite audit log)
  -> app/streamlit_app.py            (dashboard)
```

## How to run

```bash
pip install -e ".[dashboard,dev]"
python scripts/download_data.py          # ~120 MB raw HMDA CSVs
PYTHONPATH=src python -m mortgage_risk.pipeline
python -m pytest -q                       # 9 tests
PYTHONPATH=src uvicorn mortgage_risk.api:app --reload
streamlit run app/streamlit_app.py
```

Example score request:

```bash
curl -X POST localhost:8000/score -H 'Content-Type: application/json' -d '{
  "loan_amount": 600000, "income_thousands": 90, "property_value": 650000,
  "debt_to_income_ratio": ">60%"}'
```

## Data

CFPB/FFIEC HMDA public Loan Application Register via the Data Browser API,
Massachusetts, originated + denied, 2024–2025. Scope: retail, owner-occupied,
non-reverse, purchase/refinance/cash-out/home-improvement, $10k–$3M.
2024: 113,594 in scope (20.4% denied). 2025: 124,928 (18.4% denied).
See `reports/data_notes.md` and `reports/model_card.md`.

## Limitations & next steps

- No credit score, reserves, or employment history in HMDA — the score is a triage
  signal, not an underwriting decision, and group disparities cannot be fully explained
  or excused with these fields.
- Massachusetts only, lenders pooled; a production version trains per-lender with that
  lender's own outcomes and adverse-action reason codes, and adds withdrawn/incomplete
  fall-through as a second target.
- Next: counterfactual "what would have to change" explanations (e.g. DTI cure amount),
  drift monitoring per HMDA year, and a cure-rate experiment design to prove the senior
  second look actually converts denials rather than just predicting them.

## Stack

Python, pandas, scikit-learn, LightGBM, FastAPI + Pydantic, Streamlit, SQLite audit log,
matplotlib, pytest, Docker, GitHub Actions (template in `docs/ci.yml.template`).
