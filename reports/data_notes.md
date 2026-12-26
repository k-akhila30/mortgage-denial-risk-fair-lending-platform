# Data notes

- **Source:** CFPB/FFIEC HMDA Data Browser API
  (`https://ffiec.cfpb.gov/v2/data-browser-api/view/csv`), Massachusetts,
  `actions_taken=1,3` (originated, denied), years 2024 and 2025. Public data, no key.
  Refresh: `python scripts/download_data.py` (raw CSVs ~60 MB/year, not committed).
- **Scope filter:** retail (not business/commercial), owner-occupied principal residence,
  not reverse mortgage, loan purpose purchase/home-improvement/refinance/cash-out,
  loan amount $10k–$3M. 2024: 155,385 downloaded → 113,594 in scope.
  2025: 170,719 → 124,928.
- **Messy fields handled:** DTI arrives as exact values, ranges (`30%-<36%`), caps
  (`<20%`, `>60%`), `Exempt`, or blank — parsed to midpoints with a was-range flag.
  Income is reported in $ thousands. LTV/property value/income have `Exempt`/blank
  values — kept as missing with indicators, never silently zero-filled.
- **No private data:** HMDA public LAR is de-identified by design (no names, addresses,
  or credit scores). Protected attributes are used only in the aggregate audit table.
