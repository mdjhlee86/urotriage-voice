"""Parity tests: the Relate graph must agree with the deterministic code.

The existing code (engine.py / state_machine.py) is the comparison
baseline ONLY — the execution path reads the graph. Every case below
compares a graph answer against an engine function, never against a
hand-written expectation.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from engine import (  # noqa: E402
    HIGH_RISK, IPSS_ITEMS, OABSS_MAX, RED_FLAGS, classify, recommended_scales,
    urgent_flag,
)
from state_machine import (  # noqa: E402
    COMPLAINT_FLAGS, IIEF5_QUESTIONS, IPSS_QUESTIONS, OABSS_QUESTIONS,
    STRINGS, VOIDING_SYMPTOMS, _targeted_flag_indices,
)

ALL_SYMPTOMS = [
    "nocturia", "frequency", "urgency", "weak_stream", "residual",
    "intermittency", "straining", "dysuria", "hematuria", "flank_pain",
    "stone_history", "erectile_difficulty", "testicular_pain", "fever",
    "anuria",
]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    from relate_seed import seed
    from relate_store import RelateStore
    path = str(tmp_path_factory.mktemp("relate-parity") / "parity.rl")
    seed(path)
    s = RelateStore(path)
    yield s
    s.close()


# ------------------------------------------------------------- classify ---

CLASSIFY_CASES = (
    [(s,) for s in ALL_SYMPTOMS]
    + [
        ("nocturia", "urgency"),
        ("flank_pain", "dysuria"),
        ("hematuria", "dysuria"),
        ("testicular_pain", "flank_pain"),
        ("erectile_difficulty", "nocturia"),
        ("dysuria", "nocturia"),
        ("flank_pain", "stone_history"),
        ("fever", "dysuria"),
        ("weak_stream", "erectile_difficulty"),
        ("testicular_pain", "hematuria", "dysuria"),
    ]
)


@pytest.mark.parametrize("symptoms", CLASSIFY_CASES)
def test_classify_parity(store, symptoms):
    assert store.classify_symptoms(set(symptoms)) == classify(set(symptoms))


def test_classify_empty_is_other(store):
    assert store.classify_symptoms(set()) == "other"
    assert classify(set()) == "other"


def test_graph_never_returns_storage(store):
    for symptoms in CLASSIFY_CASES:
        assert store.classify_symptoms(set(symptoms)) != "storage"


# ------------------------------------------------------------ red flags ---

def expected_fired(symptoms, risks):
    """Union oracle from engine functions.

    Note: the live code short-circuits on the first emergency (it
    returns one flag), while the graph reports every satisfied
    condition. The parity claim is about which flags are SATISFIED, so
    the oracle is the union of the independent rules.
    """
    symptoms, risks = set(symptoms), set(risks)
    fired = set()
    if "anuria" in symptoms:
        fired.add("anuria")
    uf = urgent_flag(symptoms, "fever" in symptoms)
    if uf:
        fired.add(uf)
    if "fever" in symptoms and risks & HIGH_RISK:
        fired.add("high_risk_fever")
    return fired


FIRED_CASES = [
    ({"flank_pain"}, set()),                 # flank alone must NOT fire
    ({"flank_pain", "fever"}, set()),
    ({"fever"}, set()),
    ({"fever", "dysuria"}, set()),
    ({"fever", "nocturia"}, set()),
    ({"fever", "hematuria"}, set()),
    ({"fever"}, {"diabetes"}),
    ({"fever"}, set()),
    ({"fever", "flank_pain"}, {"diabetes"}),
    ({"anuria"}, set()),
    ({"testicular_pain"}, set()),            # battery-only: suddenness needed
    ({"hematuria"}, set()),                  # battery-only: clot answer needed
    ({"erectile_difficulty"}, set()),        # battery-only: duration needed
    ({"dysuria"}, set()),
    (set(), set()),
    ({"flank_pain", "stone_history"}, set()),
    ({"fever", "weak_stream"}, {"single_kidney"}),
    ({"fever", "urgency"}, {"pregnant"}),
]


@pytest.mark.parametrize("symptoms,risks", FIRED_CASES)
def test_fired_red_flags_parity(store, symptoms, risks):
    assert set(store.fired_red_flags(symptoms, risks)) == expected_fired(
        symptoms, risks)


@pytest.mark.parametrize("symptom", ALL_SYMPTOMS)
def test_red_flag_candidates_parity(store, symptom):
    """HAS_REDFLAG must mirror _targeted_flag_indices (the battery)."""
    idxs = _targeted_flag_indices({symptom})
    expected = {RED_FLAGS[i][0] for i in idxs} if idxs else set()
    assert set(store.red_flags_for_symptom(symptom)) == expected


def test_no_treatment_or_guideline_nodes(store):
    rows = store._submit(lambda: store._rows(
        "MATCH (n) RETURN DISTINCT labels(n) AS labs"))
    labels = {lab for row in rows for lab in row["labs"]}
    assert "Treatment" not in labels
    assert "GuidelineSource" not in labels


# --------------------------------------------------------------- scales ---

@pytest.mark.parametrize("symptoms", CLASSIFY_CASES)
def test_scales_parity(store, symptoms):
    category = classify(set(symptoms))
    # Pre-existing engine quirk: recommended_scales returns "IIEF5"
    # while score_iief5 and every display string use "IIEF-5". The
    # graph uses the display name; normalise the oracle here.
    expected = ["IIEF-5" if s == "IIEF5" else s
                for s in recommended_scales(category, set(symptoms))]
    assert store.scales_for(category, set(symptoms)) == expected


def test_scale_items_ipss_verbatim(store):
    items = store.scale_items("IPSS")
    assert len(items) == 7
    for i, item in enumerate(items):
        assert item["idx"] == i
        assert item["name"] == IPSS_ITEMS[i]
        assert item["text_ko"] == IPSS_QUESTIONS[i]
        assert item["text_en"] == STRINGS["en"]["ipss_qs"][i]
        assert (item["min"], item["max"]) == (0, 5)


def test_scale_items_oabss_verbatim(store):
    items = store.scale_items("OABSS")
    assert len(items) == 4
    for i, item in enumerate(items):
        assert item["idx"] == i
        assert item["text_ko"] == OABSS_QUESTIONS[i][0]
        assert item["text_en"] == STRINGS["en"]["oabss_qs"][i]
        assert (item["min"], item["max"]) == (0, OABSS_MAX[i])


def test_scale_items_iief5_verbatim(store):
    items = store.scale_items("IIEF-5")
    assert len(items) == 5
    for i, item in enumerate(items):
        assert item["idx"] == i
        assert item["text_ko"] == IIEF5_QUESTIONS[i]
        assert item["text_en"] == STRINGS["en"]["iief5_qs"][i]
        assert (item["min"], item["max"]) == (1, 5)
