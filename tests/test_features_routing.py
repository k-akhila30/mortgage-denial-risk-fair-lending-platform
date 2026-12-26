import math, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from mortgage_risk.features import LEAKAGE_EXCLUDED, NUMERIC, CATEGORICAL, parse_dti, parse_number
from mortgage_risk.routing import route

def test_parse_dti_messy_values():
    assert parse_dti("42")==(42.0,0)
    assert parse_dti("30%-<36%")==(33.0,1)
    assert parse_dti("<20%")==(17.0,1)
    assert parse_dti(">60%")==(65.0,1)
    assert math.isnan(parse_dti("Exempt")[0])
    assert math.isnan(parse_dti(None)[0])

def test_parse_number_exempt():
    assert parse_number("80.00000")==80.0
    assert math.isnan(parse_number("Exempt"))

def test_no_leakage_or_protected_inputs():
    inputs=set(NUMERIC+CATEGORICAL)
    assert not inputs.intersection(LEAKAGE_EXCLUDED)

def test_routing_never_auto_denies():
    thr={"enhanced":0.2,"senior":0.5}
    for s in (0.01,0.3,0.99):
        assert route(s,thr,[])["auto_deny"] is False
    assert route(0.99,thr,[])["route"]=="senior_underwriter_second_look"
    assert route(0.01,thr,[])["route"]=="standard_queue"

def test_missing_fields_abstain_to_human():
    r=route(0.01,{"enhanced":0.2,"senior":0.5},["income"])
    assert r["route"]=="human_review_abstain"
