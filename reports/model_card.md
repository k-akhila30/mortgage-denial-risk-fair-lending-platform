# Model card — mortgage denial-risk triage

- **Task:** estimate P(application is denied) at intake for retail, owner-occupied,
  non-reverse Massachusetts mortgage applications (purchase / refinance / cash-out /
  home improvement, $10k–$3M), originated vs denied only.
- **Intended use:** route human underwriting attention (standard queue / enhanced
  document check / senior second look). **Never auto-deny.** A human makes every
  credit decision; adverse-action reasons must come from the actual file.
- **Training / test:** HMDA 2024 train (113,594 applications, 20.4% denied),
  HMDA 2025 test (124,928, 18.4% denied). Temporal split, no shuffling across years.
- **Excluded inputs:** race, ethnicity, sex, age (protected; audit-only), census tract
  and tract minority share and county (geographic proxies), and post-decision fields
  (interest rate, rate spread, loan costs, denial reasons, purchaser). The `preapproval`
  flag was also removed after a leakage check: in this originated-vs-denied slice it is
  0% denied by construction (denied preapprovals are a different action code, excluded).
- **Known limits:** HMDA has no credit score, reserves, or employment detail — the top
  unobserved drivers of real underwriting. DTI is often a range or exempt; midpoints are
  estimates. Massachusetts only; 502 lenders pooled, so lender policy differences are
  averaged, not modelled. Withdrawn/incomplete applications are out of scope, so the
  score says nothing about fall-through risk. Disparities in the audit reflect the
  historical system the model learned from; flagging more applications from a group for
  extra review is a workload/fairness cost that must be monitored, not a justification.
- **Monitoring:** re-run the fair-lending audit and calibration table on each new HMDA
  year before reusing thresholds; investigate any group whose flag-rate ratio moves
  materially while its denial-rate ratio does not.
