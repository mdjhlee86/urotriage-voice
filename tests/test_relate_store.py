"""Relate store behaviour tests (plan v3).

Covers the seed contents, the REQUIRES compound logic, session
recording with the v3 answer edge (Session -GAVE-> Answer -TO->
ScaleItem), the runtime/public store split, the worker-thread access
rules, and the read-only path.
"""

import os
import sys
from threading import Thread

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import relate_store
from relate_seed import seed
from relate_store import RelateStore, close_all_stores, get_store


@pytest.fixture()
def path(tmp_path):
    p = str(tmp_path / "store.rl")
    seed(p)
    yield p


@pytest.fixture()
def store(path):
    s = RelateStore(path)
    yield s
    s.close()


# ---------------------------------------------------------------- seed ---

def test_seed_counts(store):
    stats = store.store_stats()
    # 15 symptoms + 10 red flags + 7 groups + 3 scales + 16 items
    # + 3 actions + 3 sessions + 16 answers = 73 nodes.
    assert stats["nodes"] == 73
    # 33 HAS_REDFLAG + 5 REQUIRES + 13 INDICATES + 3 MEASURED_BY
    # + 16 HAS_ITEM + 10 ESCALATES_TO + 44 session edges = 124.
    assert stats["relationships"] == 124
    assert stats["by_label"]["Symptom"] == 15
    assert stats["by_label"]["RedFlag"] == 10
    assert stats["by_label"]["ScaleItem"] == 16
    assert stats["by_label"]["Session"] == 3
    assert stats["by_label"]["Answer"] == 16


def test_red_flag_info_compound(store):
    info = store.red_flag_info("flank_fever")
    assert set(info["requires"]) == {"flank_pain", "fever"}
    assert info["action"] == "call_911"
    assert info["kind"] == "battery"
    febrile = store.red_flag_info("febrile_uti")
    assert febrile["requires"] == ["fever"]
    assert "dysuria" in febrile["requires_any"]
    assert "nocturia" in febrile["requires_any"]
    assert febrile["action"] == "same_day_visit"
    high_risk = store.red_flag_info("high_risk_fever")
    assert high_risk["requires"] == ["fever"]
    assert "diabetes" in high_risk["requires_any_risk"]
    # Battery-only flags carry no REQUIRES edges.
    assert store.red_flag_info("testicular_pain")["requires"] == []
    assert store.red_flag_info("neuro_signs")["requires"] == []


def test_actions_for_flag(store):
    assert store.actions_for_flag("flank_fever") == ["call_911"]
    assert store.actions_for_flag("febrile_uti") == ["same_day_visit"]


# -------------------------------------------------------------- sessions ---

def test_demo_sessions(store):
    expl = store.session_explanation("demo-002")
    assert {"symptom": "flank_pain", "flag": "flank_fever",
            "action": "call_911"} in expl["why_emergency"]
    assert {"symptom": "fever", "flag": "flank_fever",
            "action": "call_911"} in expl["why_emergency"]
    demo1 = store.session_explanation("demo-001")
    answers = {(a["scale"], a["idx"]): a["value"]
               for a in demo1["answers"]}
    assert answers[("IPSS", 0)] == 3
    assert answers[("IPSS", 6)] == 4
    assert answers[("OABSS", 2)] == 3
    # 3-hop "why this scale" path exists for demo-001.
    assert any(r["grp"] == "voiding" and r["scale"] == "IPSS"
               for r in demo1["why_scale"])
    assert any(r["grp"] == "voiding" and r["scale"] == "OABSS"
               for r in demo1["why_scale"])
    # demo-003 is the IIEF-5 case.
    demo3 = store.session_explanation("demo-003")
    assert {(a["scale"], a["idx"]): a["value"]
            for a in demo3["answers"]}[("IIEF-5", 0)] == 2


def test_record_session_idempotent(store):
    store.record_session(
        "s-1", "en", ["nocturia"], "voiding", [], "scale_summary",
        [("IPSS", [1, 1, 1, 1, 1, 1, 1])])
    store.record_session(
        "s-1", "en", ["nocturia"], "voiding", [], "scale_summary",
        [("IPSS", [1, 1, 1, 1, 1, 1, 1])])
    expl = store.session_explanation("s-1")
    assert len(expl["answers"]) == 7  # not duplicated by the re-record
    stats = store.store_stats()
    assert stats["by_label"]["Session"] == 4  # 3 demo + s-1


def test_record_session_skips_unknown(store):
    store.record_session(
        "s-2", "en", ["no_such_symptom"], "no_such_group", [],
        "scale_summary", [("IPSS", [1, 1, 1, 1, 1, 1, 1])])
    expl = store.session_explanation("s-2")
    # The scale answers still record (the items exist), but no unknown
    # symptom/group node is invented and no CLASSIFIED_AS edge is made.
    assert len(expl["answers"]) == 7
    assert expl["why_scale"] == []
    stats = store.store_stats()
    assert stats["by_label"].get("Symptom") == 15  # nothing invented
    assert stats["by_label"].get("DiseaseGroup") == 7


# ------------------------------------------------------- access rules ---

def test_singleton_and_close_recreates(path):
    a = get_store(path=path)
    b = get_store(path=path)
    assert a is b
    a.close()
    c = get_store(path=path)
    assert c is not a
    assert c.classify_symptoms({"nocturia"}) == "voiding"
    c.close()


def test_threaded_access(store):
    results = {}

    def worker(i):
        results[i] = store.classify_symptoms({"nocturia", "urgency"})

    threads = [Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert results == {i: "voiding" for i in range(8)}


def test_second_writer_refused(path):
    first = RelateStore(path)
    try:
        with pytest.raises(Exception):
            RelateStore(path)
    finally:
        first.close()


def test_read_only_reader(path):
    reader = RelateStore(path, read_only=True)
    try:
        assert reader.classify_symptoms({"flank_pain"}) == "stone"
        with pytest.raises(Exception):
            reader.record_session("s-ro", "en", ["nocturia"], "voiding",
                                  [], "scale_summary", [])
    finally:
        reader.close()


def test_runtime_store_is_a_copy_not_the_committed_file(tmp_path, monkeypatch):
    """Live sessions land in the gitignored copy, never the committed file."""
    committed = str(tmp_path / "urotriage.rl")
    runtime = str(tmp_path / "urotriage-runtime.rl")
    seed(committed)
    monkeypatch.setattr(relate_store, "DEFAULT_STORE_PATH", committed)
    monkeypatch.setattr(relate_store, "RUNTIME_STORE_PATH", runtime)
    try:
        rt = get_store()  # no path -> runtime store, copied from committed
        rt.record_session("live-1", "en", ["nocturia"], "voiding", [],
                          "scale_summary",
                          [("IPSS", [2, 2, 2, 2, 2, 2, 2])])
        assert rt.store_stats()["by_label"]["Session"] == 4
        # The committed file is untouched.
        pub = RelateStore(committed, read_only=True)
        try:
            assert pub.store_stats()["by_label"]["Session"] == 3
            assert pub.session_explanation("live-1")["answers"] == []
        finally:
            pub.close()
    finally:
        close_all_stores()
