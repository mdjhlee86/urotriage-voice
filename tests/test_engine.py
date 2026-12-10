import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from engine import *

def test_red_flag_emergency():
    r = screen_red_flags({"flank_fever": True})
    assert r["emergency"] and "flank_fever" in r["flags"]

def test_high_risk_fever():
    r = screen_red_flags({"fever": True}, {"diabetes"})
    assert r["emergency"]

def test_no_emergency():
    r = screen_red_flags({"fever": True}, set())
    assert not r["emergency"]

def test_classify_stone_first():
    assert classify({"flank_pain", "frequency"}) == "stone"

def test_ipss():
    r = score_ipss([3, 2, 1, 4, 3, 2, 2], qol=4)
    assert r["total"] == 17 and r["severity"] == "중등증"
    assert r["voiding_subscore"] == 9 and r["storage_subscore"] == 8

def test_ipss_missing():
    r = score_ipss([1, None, 0, 0, 0, 0, 0])
    assert not r["complete"] and r["missing_items"] == ["빈뇨"]

def test_oabss():
    r = score_oabss([1, 2, 3, 1])
    assert r["total"] == 7 and r["oab_criteria_met"] and r["severity"] == "중등증"

def test_iief5():
    assert score_iief5([5, 5, 5, 5, 4])["severity"] == "정상"
    assert score_iief5([2, 2, 2, 2, 2])["severity"] == "중등도"
    assert score_iief5([1]*5, sexually_active=False)["valid"] is False

if __name__ == "__main__":
    fns = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for f in fns: f(); print(f.__name__, "OK")
    print(f"{len(fns)} tests passed")
