import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import llm  # noqa: E402
from state_machine import TriageSession, State  # noqa: E402


@pytest.fixture(autouse=True)
def rules_only(monkeypatch):
    monkeypatch.setattr(llm, "llm_available", lambda: False)


def at(state, lang="en", **attrs):
    s = TriageSession(lang=lang)
    s.state = state
    for k, v in attrs.items():
        setattr(s, k, v)
    return s


@pytest.mark.parametrize("text", [
    "I don't know, I cannot urinate", "No, wait, I can't urinate",
    "아니요, 소변이 안 나와요",
])
def test_described_symptom_beats_no(text):
    s = at(State.REDFLAG)
    s.handle(text)
    assert s.emergency


@pytest.mark.parametrize("text", ["no", "No.", "No, I don't", "I don't",
                                  "No, there isn't", "아니요", "없어요"])
def test_plain_no_advances(text):
    s = at(State.REDFLAG)
    s.handle(text)
    assert not s.emergency and s.red_flag_idx == 1


def test_unsure_twice_goes_to_safe_side():
    s = at(State.REDFLAG)
    s.handle("I'm not sure")
    assert not s.emergency
    s.handle("I don't know")
    assert s.emergency


@pytest.mark.parametrize("text,fever", [
    ("burning and fever", False), ("it hurts when I pee", True),
    ("pain in my side", True),
])
def test_fever_combinations_stop_triage(text, fever):
    s = at(State.CLASSIFY, has_fever=fever)
    s.handle(text)
    assert s.state == State.EMERGENCY


@pytest.mark.parametrize("text,category", [
    ("a weak urine stream", "voiding"), ("pain in my side", "stone"),
    ("it hurts when I pee", "infection"), ("소변 볼 때 아파요", "infection"),
    ("I pee blood", "hematuria"), ("my testicle hurts", "scrotal"),
    ("burning, no fever", "infection"),
    ("blood in urine", "hematuria"), ("혈뇨가 있어요", "hematuria"),
])
def test_classification(text, category):
    s = at(State.CLASSIFY)
    s.handle(text)
    assert s.category == category and not s.emergency


def test_unknown_symptom_is_reasked_once():
    s = at(State.CLASSIFY)
    s.handle("something feels odd")
    assert s.state == State.CLASSIFY


def test_llm_can_only_add_allowed_ids(monkeypatch):
    monkeypatch.setattr(llm, "llm_available", lambda: True)
    client = llm.LLMClient()
    monkeypatch.setattr(client, "_call_deepseek", lambda p: json.dumps(
        {"symptoms": ["weak_stream", "made_up"]}))
    assert llm.extract_symptoms(client, "pain in my side") == {
        "flank_pain", "weak_stream"}


@pytest.mark.parametrize("bad", ["not json", "[1]", '{"symptoms": 3}'])
def test_llm_garbage_keeps_rules(monkeypatch, bad):
    monkeypatch.setattr(llm, "llm_available", lambda: True)
    client = llm.LLMClient()
    monkeypatch.setattr(client, "_call_deepseek", lambda p: bad)
    assert llm.extract_symptoms(client, "pain in my side") == {"flank_pain"}


@pytest.mark.parametrize("text", ["sudden urge to pee", "no blood in urine"])
def test_no_false_deterioration(text):
    assert not TriageSession().check_deterioration(text)


def test_oabss_wording_and_frequency_answers():
    s = at(State.SCALE_OABSS)
    s.handle("10 times a day")
    s.handle("2 times")
    assert s.oabss_answers[:2] == [1, 2]
    assert "less than once a week" in s._current_question()
    s.handle("3 times a day")          # must not be stored as option 3
    assert s.oabss_idx == 2
    s.handle("4")
    assert s.oabss_answers[2] == 4


@pytest.mark.parametrize("lang", ["en", "ko"])
@pytest.mark.parametrize("digit", ["1", "2"])
def test_dtmf_digit_is_kept_on_scales(lang, digit):
    s = at(State.SCALE_IPSS, lang=lang)
    s.handle_dtmf(digit)
    assert s.ipss_answers[0] == int(digit)


def test_dtmf_yes_no_on_redflag():
    s = at(State.REDFLAG)
    s.handle_dtmf("2")
    assert s.red_flag_idx == 1


@pytest.mark.parametrize("text", ["okay", "go ahead"])
def test_consent_words(text):
    s = at(State.START)
    s.handle(text)
    assert s.state == State.RISKS
