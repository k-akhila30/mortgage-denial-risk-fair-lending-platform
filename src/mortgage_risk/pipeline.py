"""End-to-end pipeline: HMDA MA 2024 (train) -> 2025 (test).

Business question: which retail mortgage applications are most likely to be
denied, so underwriting can give them a senior second look / early document
check instead of discovering a curable defect late — without ever auto-denying,
and with a fair-lending audit of who gets flagged.
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import lightgbm as lgb

from .features import CATEGORICAL, NUMERIC, build_features, scope_filter
from .routing import route

ROOT = Path(__file__).resolve().parents[2]
DENIAL_REASONS = {1:"Debt-to-income ratio",2:"Employment history",3:"Credit history",
 4:"Collateral",5:"Insufficient cash (down payment/closing)",6:"Unverifiable information",
 7:"Credit application incomplete",8:"Mortgage insurance denied",9:"Other",10:"Not applicable"}

def load(year: int) -> pd.DataFrame:
    p = ROOT/"data/raw"/f"hmda_ma_{year}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing — run scripts/download_data.py first")
    df = pd.read_csv(p, low_memory=False)
    df = scope_filter(df)
    df["denied"] = (df["action_taken"]==3).astype(int)
    return df

def metrics(y, p, thr=0.5):
    return {"roc_auc":round(float(roc_auc_score(y,p)),4),
            "pr_auc":round(float(average_precision_score(y,p)),4),
            "brier":round(float(brier_score_loss(y,p)),4),
            "f1_at_0.5":round(float(f1_score(y,p>=thr)),4)}

def main():
    train_raw, test_raw = load(2024), load(2025)
    Xtr_full, Xte = build_features(train_raw), build_features(test_raw)
    ytr_full, yte = train_raw["denied"].values, test_raw["denied"].values
    Xtr, Xval, ytr, yval = train_test_split(Xtr_full, ytr_full, test_size=0.2,
                                            random_state=42, stratify=ytr_full)

    # --- Baseline: logistic regression ---
    pre = ColumnTransformer([
        ("num", Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp",SimpleImputer(strategy="most_frequent")),
                          ("oh",OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL)])
    logit = Pipeline([("pre",pre),("clf",LogisticRegression(max_iter=1000,C=0.1))])
    logit.fit(Xtr, ytr)
    p_logit = logit.predict_proba(Xte)[:,1]

    # --- Advanced: LightGBM, native categoricals, early stop on 2024 val ---
    def prep_lgb(X):
        X = X.copy()
        for c in CATEGORICAL: X[c] = X[c].astype("category")
        return X
    dtr = lgb.Dataset(prep_lgb(Xtr), label=ytr, categorical_feature=CATEGORICAL)
    dval = lgb.Dataset(prep_lgb(Xval), label=yval, reference=dtr)
    params = {"objective":"binary","metric":"auc","learning_rate":0.05,"num_leaves":63,
              "min_data_in_leaf":200,"feature_fraction":0.9,"bagging_fraction":0.9,
              "bagging_freq":1,"seed":42,"verbose":-1}
    booster = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dval],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    p_val = booster.predict(prep_lgb(Xval), num_iteration=booster.best_iteration)
    p_test = booster.predict(prep_lgb(Xte), num_iteration=booster.best_iteration)

    # Routing thresholds from 2024 validation quantiles: top 10% senior, next 20% enhanced
    thresholds = {"enhanced":round(float(np.quantile(p_val,0.70)),4),
                  "senior":round(float(np.quantile(p_val,0.90)),4)}

    out = ROOT/"data/processed"; out.mkdir(parents=True, exist_ok=True)
    (ROOT/"models").mkdir(exist_ok=True); (ROOT/"reports/figures").mkdir(parents=True, exist_ok=True)
    booster.save_model(str(ROOT/"models/lightgbm_denial_risk.txt"), num_iteration=booster.best_iteration)
    schema = {"numeric":NUMERIC,"categorical":CATEGORICAL,"thresholds":thresholds,
              "categories":{c:sorted(Xtr_full[c].astype(str).unique().tolist()) for c in CATEGORICAL},
              "best_iteration":int(booster.best_iteration)}
    (ROOT/"models/feature_schema.json").write_text(json.dumps(schema,indent=2))

    # --- Routing evaluation on 2025 ---
    routes = [route(float(p), thresholds, [])["route"] for p in p_test]
    scored = test_raw[["derived_race","derived_ethnicity","derived_sex","applicant_age",
                       "county_code","loan_purpose","loan_type","denied"]].copy()
    scored["score"] = p_test; scored["route"] = routes
    scored["flagged"] = scored["route"]!="standard_queue"
    route_eval = (scored.groupby("route").agg(applications=("denied","size"),
                  share=("denied",lambda s: len(s)/len(scored)),
                  denial_rate=("denied","mean"),
                  denials_captured=("denied","sum")).reset_index())
    route_eval["share_of_all_denials"] = route_eval["denials_captured"]/scored["denied"].sum()
    route_eval.to_csv(out/"routing_evaluation_2025.csv", index=False)

    # Decile capture
    scored["decile"] = pd.qcut(scored["score"],10,labels=False,duplicates="drop")+1
    dec = scored.groupby("decile").agg(n=("denied","size"),denial_rate=("denied","mean"),
                                       denials=("denied","sum")).reset_index()
    dec["cum_share_denials"] = dec.sort_values("decile",ascending=False)["denials"].cumsum().values[::-1]/scored["denied"].sum() if False else np.nan
    top = dec.sort_values("decile",ascending=False).copy()
    top["cum_share_denials"] = top["denials"].cumsum()/scored["denied"].sum()
    top.to_csv(out/"decile_capture_2025.csv", index=False)

    # --- Fair-lending audit (audit-only attributes, never model inputs) ---
    def audit(col, reference):
        rows=[]
        for g, sub in scored.groupby(col):
            if len(sub) < 200: continue
            rows.append({"attribute":col,"group":g,"n":len(sub),
                "denial_rate":round(float(sub["denied"].mean()),4),
                "flag_rate":round(float(sub["flagged"].mean()),4),
                "senior_rate":round(float((sub["route"]=="senior_underwriter_second_look").mean()),4),
                "tpr_flag_among_denied":round(float(sub.loc[sub.denied==1,"flagged"].mean()),4) if (sub.denied==1).any() else None,
                "fpr_flag_among_originated":round(float(sub.loc[sub.denied==0,"flagged"].mean()),4) if (sub.denied==0).any() else None,
                "mean_predicted":round(float(sub["score"].mean()),4),
                "calibration_gap_pred_minus_actual":round(float(sub["score"].mean()-sub["denied"].mean()),4)})
        df = pd.DataFrame(rows)
        ref = df.loc[df.group==reference]
        if len(ref):
            df["denial_rate_ratio_vs_reference"] = (df["denial_rate"]/float(ref["denial_rate"].iloc[0])).round(3)
            df["flag_rate_ratio_vs_reference"] = (df["flag_rate"]/float(ref["flag_rate"].iloc[0])).round(3)
        return df
    audit_df = pd.concat([audit("derived_race","White"),
                          audit("derived_ethnicity","Not Hispanic or Latino"),
                          audit("derived_sex","Male")], ignore_index=True)
    audit_df.to_csv(out/"fair_lending_audit_2025.csv", index=False)

    # --- Analytics ---
    def breakdown(df, col, label_map=None):
        g = df.groupby(col).agg(n=("denied","size"),denial_rate=("denied","mean")).reset_index()
        if label_map: g[col] = g[col].map(lambda v: label_map.get(v,v))
        return g.sort_values("denial_rate",ascending=False)
    purpose_map={1:"Home purchase",2:"Home improvement",31:"Refinance",32:"Cash-out refinance"}
    type_map={1:"Conventional",2:"FHA",3:"VA",4:"USDA RHS/FSA"}
    breakdown(test_raw,"loan_purpose",purpose_map).to_csv(out/"denial_by_purpose_2025.csv",index=False)
    breakdown(test_raw,"loan_type",type_map).to_csv(out/"denial_by_loan_type_2025.csv",index=False)
    dti_band = pd.cut(Xte["dti_mid"],[-1,20,30,36,43,50,100],labels=["<20","20-30","30-36","36-43","43-50","50+"])
    tmp=pd.DataFrame({"dti_band":dti_band,"denied":yte})
    tmp.groupby("dti_band",observed=True).agg(n=("denied","size"),denial_rate=("denied","mean")).reset_index().to_csv(out/"denial_by_dti_band_2025.csv",index=False)
    ltv_band = pd.cut(Xte["ltv"],[-1,60,80,90,95,200],labels=["<=60","60-80","80-90","90-95","95+"])
    tmp=pd.DataFrame({"ltv_band":ltv_band,"denied":yte})
    tmp.groupby("ltv_band",observed=True).agg(n=("denied","size"),denial_rate=("denied","mean")).reset_index().to_csv(out/"denial_by_ltv_band_2025.csv",index=False)
    denied_only = test_raw[test_raw.denied==1]
    reasons = (denied_only["denial_reason-1"].value_counts(normalize=True).rename("share_of_denied")
               .reset_index().rename(columns={"denial_reason-1":"code"}))
    reasons["reason"] = reasons["code"].map(DENIAL_REASONS)
    reasons.to_csv(out/"denial_reasons_2025.csv",index=False)
    county = breakdown(test_raw,"county_code")
    county[county.n>=1000].to_csv(out/"denial_by_county_2025.csv",index=False)
    lender_share = test_raw["lei"].value_counts(normalize=True)
    imp = pd.DataFrame({"feature":booster.feature_name(),
                        "gain":booster.feature_importance("gain")}).sort_values("gain",ascending=False)
    imp["gain_share"] = imp["gain"]/imp["gain"].sum()
    imp.to_csv(out/"feature_importance.csv",index=False)

    # Calibration by score decile
    calib = scored.groupby("decile").agg(mean_predicted=("score","mean"),
                                         actual_denial_rate=("denied","mean"),n=("denied","size")).reset_index()
    calib.to_csv(out/"calibration_2025.csv",index=False)

    # Cost/workload scenario (assumptions, NOT measured savings)
    n_enh = int((scored.route=="enhanced_document_check").sum())
    n_sen = int((scored.route=="senior_underwriter_second_look").sum())
    flagged_denials = int(scored.loc[scored.flagged,"denied"].sum())
    scenario = {"assumptions":{"enhanced_review_cost_usd":45,"senior_review_cost_usd":120,
                "note":"Illustrative unit costs for capacity planning; replace with the lender's actuals. Not measured savings."},
        "flagged_applications":int(scored.flagged.sum()),"enhanced":n_enh,"senior":n_sen,
        "review_cost_usd":n_enh*45+n_sen*120,
        "denials_in_flagged_queue":flagged_denials,
        "share_of_all_denials_in_flagged_queue":round(flagged_denials/int(scored.denied.sum()),4),
        "random_review_same_volume_expected_denials":round(float(scored.flagged.mean()*scored.denied.sum()),1)}
    (out/"routing_cost_scenario.json").write_text(json.dumps(scenario,indent=2))

    result = {
      "scope":"Massachusetts, retail owner-occupied non-reverse purchase/refi/improvement, loan $10k-$3M, originated vs denied only",
      "train_year":2024,"test_year":2025,
      "train_n":int(len(train_raw)),"test_n":int(len(test_raw)),
      "train_denial_rate":round(float(ytr_full.mean()),4),
      "test_denial_rate":round(float(yte.mean()),4),
      "logistic_baseline_2025":metrics(yte,p_logit),
      "lightgbm_2025":metrics(yte,p_test),
      "lightgbm_best_iteration":int(booster.best_iteration),
      "thresholds_from_2024_validation":thresholds,
      "routing_2025":route_eval.round(4).to_dict("records"),
      "lender_concentration_2025":{"distinct_lenders":int(test_raw.lei.nunique()),
        "top10_share":round(float(lender_share.head(10).sum()),4)},
      "scenario":scenario}
    (ROOT/"reports/metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

    # --- Figures (SVG, portfolio style) ---
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    d=breakdown(test_raw,"loan_purpose",purpose_map)
    axes[0].barh(d["loan_purpose"],d["denial_rate"]*100,color="#2563eb"); axes[0].set_xlabel("Denied (%)"); axes[0].set_title("2025 denial rate by purpose (MA scope)")
    r=reasons[reasons.code!=10].head(6).iloc[::-1]
    axes[1].barh(r["reason"],r["share_of_denied"]*100,color="#dc2626"); axes[1].set_xlabel("Share of denied (%)"); axes[1].set_title("Primary denial reason, 2025")
    fig.tight_layout(); fig.savefig(ROOT/"reports/figures/denial_landscape.svg"); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    axes[0].plot(calib.decile,calib.mean_predicted*100,marker="o",label="Mean predicted")
    axes[0].plot(calib.decile,calib.actual_denial_rate*100,marker="s",label="Actual denied")
    axes[0].set_xlabel("Score decile (10 = riskiest)"); axes[0].set_ylabel("%"); axes[0].legend(); axes[0].set_title("Calibration on 2025 (trained 2024)")
    axes[1].bar(top.decile.astype(str),top.cum_share_denials*100,color="#059669")
    axes[1].set_xlabel("Top deciles reviewed"); axes[1].set_ylabel("Cumulative % of denials captured")
    axes[1].set_title("Reviewing riskiest first captures denials early")
    fig.tight_layout(); fig.savefig(ROOT/"reports/figures/calibration_capture.svg"); plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,3.8))
    race=audit_df[audit_df.attribute=="derived_race"].sort_values("denial_rate")
    ax.barh(race.group,race.denial_rate*100,color="#7c3aed",alpha=.85,label="Actual denial rate")
    ax.barh(race.group,race.flag_rate*100,color="none",edgecolor="#111827",label="Flagged for extra review")
    ax.set_xlabel("%"); ax.legend(); ax.set_title("Fair-lending audit 2025: denial vs flag rate by race (audit-only field)")
    fig.tight_layout(); fig.savefig(ROOT/"reports/figures/fair_lending_audit.svg"); plt.close(fig)

if __name__=="__main__":
    main()
