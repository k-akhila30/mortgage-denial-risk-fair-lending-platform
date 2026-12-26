import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from fastapi.testclient import TestClient
from mortgage_risk.api import app
client=TestClient(app)

def test_health():
    assert client.get("/health").json()["auto_deny"] is False

def test_score_high_dti():
    r=client.post("/score",json={"loan_amount":600000,"income_thousands":90,
        "property_value":650000,"debt_to_income_ratio":">60%"})
    assert r.status_code==200
    body=r.json(); assert 0<=body["denial_risk_score"]<=1; assert body["auto_deny"] is False

def test_score_missing_abstains():
    r=client.post("/score",json={"loan_amount":400000})
    assert r.json()["route"]=="human_review_abstain"

def test_validation_rejects_bad_loan():
    assert client.post("/score",json={"loan_amount":-5}).status_code==422
