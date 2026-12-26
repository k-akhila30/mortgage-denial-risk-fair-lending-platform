"""FastAPI scoring service. Every score is audit-logged to SQLite.
The service routes human attention; it never denies an application."""
from __future__ import annotations
import json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
import lightgbm as lgb
from .features import CATEGORICAL, NUMERIC, build_features
from .routing import drivers, route

ROOT=Path(__file__).resolve().parents[2]
app=FastAPI(title="Mortgage Denial-Risk Triage",version="0.1.0")
_booster=None; _schema=None

def load():
    global _booster,_schema
    if _booster is None:
        _booster=lgb.Booster(model_file=str(ROOT/"models/lightgbm_denial_risk.txt"))
        _schema=json.loads((ROOT/"models/feature_schema.json").read_text())
    return _booster,_schema

class Application(BaseModel):
    loan_amount: float=Field(gt=0,le=3_000_000)
    income_thousands: Optional[float]=Field(default=None,ge=0)
    property_value: Optional[float]=Field(default=None,gt=0)
    loan_to_value_ratio: Optional[float]=Field(default=None,ge=0,le=200)
    debt_to_income_ratio: Optional[str]=None  # messy on purpose: "42", "50%-60%", ">60%"
    loan_term_months: Optional[float]=Field(default=360,gt=0,le=600)
    tract_to_msa_income_percentage: Optional[float]=None
    loan_type: str="1"; loan_purpose: str="1"; lien_status: str="1"
    construction_method: str="1"; total_units: str="1"
    conforming_loan_limit: str="C"
    open_end_line_of_credit: str="2"; negative_amortization: str="2"
    interest_only_payment: str="2"; balloon_payment: str="2"
    submission_of_application: str="1"

def audit_log(payload: dict, result: dict):
    db=ROOT/"data/processed/audit_log.sqlite"; db.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE IF NOT EXISTS scores (ts TEXT, route TEXT, score REAL, payload TEXT)")
        con.execute("INSERT INTO scores VALUES (?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(),result["route"],result.get("denial_risk_score"),json.dumps(payload)))

@app.get("/health")
def health(): return {"status":"ok","auto_deny":False}

@app.post("/score")
def score(app_in: Application):
    booster,schema=load()
    missing=[]
    if app_in.income_thousands is None: missing.append("income")
    if app_in.debt_to_income_ratio is None: missing.append("debt_to_income_ratio")
    if app_in.loan_to_value_ratio is None and app_in.property_value is None:
        missing.append("loan_to_value_ratio/property_value")
    raw=pd.DataFrame([{
        "loan_amount":app_in.loan_amount,"income":app_in.income_thousands,
        "property_value":app_in.property_value,
        "loan_to_value_ratio":app_in.loan_to_value_ratio if app_in.loan_to_value_ratio is not None
            else (100*app_in.loan_amount/app_in.property_value if app_in.property_value else None),
        "debt_to_income_ratio":app_in.debt_to_income_ratio,"loan_term":app_in.loan_term_months,
        "tract_to_msa_income_percentage":app_in.tract_to_msa_income_percentage,
        **{c:getattr(app_in,c) for c in CATEGORICAL}}])
    X=build_features(raw)
    for c in CATEGORICAL:
        vals=X[c].astype(str); cats=schema["categories"][c]
        X[c]=pd.Categorical(vals.where(vals.isin(cats),cats[0]),categories=cats)
    p=float(booster.predict(X[NUMERIC+CATEGORICAL])[0])
    decision=route(p,schema["thresholds"],missing)
    result={"denial_risk_score":round(p,4),**decision,
            "drivers":drivers(X.iloc[0].to_dict()),
            "note":"Triage only. A human underwriter makes the credit decision; this score must not be used to auto-deny."}
    audit_log(app_in.model_dump(),result)
    return result
