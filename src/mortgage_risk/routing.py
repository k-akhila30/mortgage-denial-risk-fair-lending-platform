"""Human-review routing. The score NEVER auto-denies an application.
It only decides how much human attention an application gets, and in
what order. Missing key fields abstain to a human instead of guessing."""
from __future__ import annotations

def route(score: float, thresholds: dict, missing_key_fields: list[str]) -> dict:
    if missing_key_fields:
        return {"route":"human_review_abstain","reason":f"Missing key field(s): {', '.join(missing_key_fields)} — a person must complete the file before scoring is trusted.",
                "sla_hours":48,"auto_deny":False}
    if score >= thresholds["senior"]:
        return {"route":"senior_underwriter_second_look","reason":"Highest predicted denial risk: senior underwriter reviews first, checks for a curable defect (documentation, DTI/LTV structure) before any adverse decision, and pre-writes the specific adverse-action reasons if denial stands.",
                "sla_hours":24,"auto_deny":False}
    if score >= thresholds["enhanced"]:
        return {"route":"enhanced_document_check","reason":"Elevated predicted denial risk: verify income/DTI/LTV documents up front so the file does not fail late for a fixable reason.",
                "sla_hours":72,"auto_deny":False}
    return {"route":"standard_queue","reason":"Lower predicted denial risk: standard underwriting queue, no extra checks.",
            "sla_hours":120,"auto_deny":False}

def drivers(features: dict) -> list[str]:
    """Plain-English, checkable drivers — not a black-box attribution claim."""
    out=[]
    dti=features.get("dti_mid"); ltv=features.get("ltv"); lti=features.get("loan_to_income")
    if dti is not None and dti==dti and dti>=50: out.append(f"Debt-to-income ratio is {dti:.0f}% (50%+ is where denials concentrate)")
    if ltv is not None and ltv==ltv and ltv>90: out.append(f"Loan-to-value is {ltv:.0f}% (above 90%, little equity cushion)")
    if lti is not None and lti==lti and lti>5: out.append(f"Loan is {lti:.1f}x annual income")
    if features.get("income_missing"): out.append("Income not reported — verify before relying on the score")
    if features.get("dti_missing"): out.append("DTI not reported/exempt — verify before relying on the score")
    return out or ["No single dominant driver; score reflects the combination of loan structure fields"]
