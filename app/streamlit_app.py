import json
from pathlib import Path
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title="Mortgage Denial-Risk Triage",layout="wide")
st.title("Mortgage denial-risk triage — with a fair-lending audit")
st.caption("Massachusetts HMDA 2024 (train) → 2025 (test). The score routes human attention; it never auto-denies.")
metrics=json.loads((ROOT/"reports/metrics.json").read_text())
c1,c2,c3,c4=st.columns(4)
c1.metric("2025 applications scored",f"{metrics['test_n']:,}")
c2.metric("2025 denial rate",f"{metrics['test_denial_rate']:.1%}")
c3.metric("LightGBM ROC-AUC (2025)",metrics["lightgbm_2025"]["roc_auc"])
c4.metric("Logistic baseline ROC-AUC",metrics["logistic_baseline_2025"]["roc_auc"])
st.subheader("Who gets extra human review, and what it captures")
st.dataframe(pd.read_csv(ROOT/"data/processed/routing_evaluation_2025.csv"),use_container_width=True)
st.subheader("Fair-lending audit (protected fields are audit-only, never model inputs)")
st.dataframe(pd.read_csv(ROOT/"data/processed/fair_lending_audit_2025.csv"),use_container_width=True)
st.subheader("Denial landscape")
left,right=st.columns(2)
left.dataframe(pd.read_csv(ROOT/"data/processed/denial_by_purpose_2025.csv"),use_container_width=True)
right.dataframe(pd.read_csv(ROOT/"data/processed/denial_reasons_2025.csv"),use_container_width=True)
st.info("Try the API: `uvicorn mortgage_risk.api:app --reload` then POST /score. Missing income/DTI/LTV abstains to human review.")
