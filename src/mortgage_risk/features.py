"""Feature parsing for messy HMDA fields.

Design rule (fair lending): protected attributes (race, ethnicity, sex, age)
and close geographic proxies (census tract, tract minority share, county)
are NEVER model inputs. They are carried separately, audit-only.
Post-decision fields (interest rate, rate spread, loan costs, denial
reasons, purchaser) are also excluded: they leak the outcome.
"""
from __future__ import annotations
import math, re
import numpy as np
import pandas as pd

NUMERIC = ["log_loan_amount","log_income","log_property_value","ltv","dti_mid",
           "dti_is_range","loan_term","loan_to_income","tract_to_msa_income_pct",
           "income_missing","ltv_missing","dti_missing","property_value_missing"]
CATEGORICAL = ["loan_type","loan_purpose","lien_status","construction_method",
               "total_units","conforming_loan_limit",
               "open_end_line_of_credit","negative_amortization",
               "interest_only_payment","balloon_payment","submission_of_application"]
AUDIT_ONLY = ["derived_race","derived_ethnicity","derived_sex","applicant_age","county_code"]
LEAKAGE_EXCLUDED = ["preapproval","interest_rate","rate_spread","total_loan_costs","origination_charges",
                    "denial_reason-1","purchaser_type","derived_race","derived_ethnicity",
                    "derived_sex","applicant_age","census_tract","tract_minority_population_percent"]

def parse_dti(value) -> tuple[float, int]:
    """HMDA DTI is messy: '42', '<20%', '30%-<36%', '50%-60%', '>60%', 'Exempt', NaN.
    Return (midpoint estimate, was_range). Exempt/NA -> (nan, 0)."""
    if value is None or (isinstance(value,float) and math.isnan(value)):
        return (float("nan"),0)
    s=str(value).strip()
    if s in ("","Exempt","NA","1111","nan"): return (float("nan"),0)
    if s=="<20%": return (17.0,1)
    if s==">60%": return (65.0,1)
    m=re.match(r"(\d+)%-<?(\d+)%",s)
    if m: return ((float(m.group(1))+float(m.group(2)))/2,1)
    try: return (float(s),0)
    except ValueError: return (float("nan"),0)

def parse_number(value) -> float:
    if value is None: return float("nan")
    s=str(value).strip().replace(",","")
    if s in ("","Exempt","NA","1111","nan","8888"): return float("nan")
    try: return float(s)
    except ValueError: return float("nan")

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out=pd.DataFrame(index=df.index)
    loan=df["loan_amount"].map(parse_number)
    income=df["income"].map(parse_number)*1000.0  # HMDA income is $ thousands
    prop=df["property_value"].map(parse_number)
    ltv=df["loan_to_value_ratio"].map(parse_number)
    dti=df["debt_to_income_ratio"].map(parse_dti)
    out["log_loan_amount"]=np.log1p(loan.clip(lower=0))
    out["log_income"]=np.log1p(income.clip(lower=0))
    out["log_property_value"]=np.log1p(prop.clip(lower=0))
    out["ltv"]=ltv.clip(0,200)
    out["dti_mid"]=[x[0] for x in dti]
    out["dti_is_range"]=[x[1] for x in dti]
    out["loan_term"]=df["loan_term"].map(parse_number).clip(0,600)
    out["loan_to_income"]=(loan/income.replace(0,np.nan)).clip(0,50)
    out["tract_to_msa_income_pct"]=df["tract_to_msa_income_percentage"].map(parse_number).clip(0,500)
    out["income_missing"]=income.isna().astype(int)
    out["ltv_missing"]=ltv.isna().astype(int)
    out["dti_missing"]=out["dti_mid"].isna().astype(int)
    out["property_value_missing"]=prop.isna().astype(int)
    for c in CATEGORICAL:
        out[c]=df[c].astype(str).fillna("missing") if c in df else "missing"
    return out

def scope_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Retail, owner-occupied, non-reverse, purchase/refi/improvement scope.
    The stakeholder decision is pre-underwriting triage for this book;
    commercial and investor loans follow a different process."""
    m=((df["business_or_commercial_purpose"]==2)&(df["reverse_mortgage"]==2)
       &(df["occupancy_type"]==1)&(df["loan_purpose"].isin([1,2,31,32]))
       &(df["loan_amount"].between(10_000,3_000_000)))
    return df.loc[m].copy()
