
import sys
import os

# Ensure src is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from state_machine import TriageSession, State
from llm import parse_yes_no, parse_int_in_range, map_symptoms, detect_language_switch
from engine import score_ipss


def _to_redflag(session, lang="en"):
    """Drive a fresh session through consent + both risk questions
    (both 'no') and leave it at the first red-flag question."""
    no = "아니오" if lang == "ko" else "no"
    yes = "네" if lang == "ko" else "yes"
    session.start()
    session.handle(yes)
    session.handle(no)  # risk Q1
    session.handle(no)  # risk Q2 (fever)
    assert session.state == State.REDFLAG


def test_english_default_greeting():
    session = TriageSession()
    assert session.lang == "en"
    greeting = session.start()
    assert "AI assistant" in greeting
    assert "diagnosis" in greeting


def test_switch_en_to_ko():
    session = TriageSession()
    session.start()
    reply = session.handle("switch to Korean")
    assert session.lang == "ko"
    assert session.state == State.START
    assert "한국어로 바꾸겠습니다" in reply
    assert "AI 안내" in reply
    reply = session.handle("네")
    assert session.state == State.RISKS


def test_switch_ko_to_en():
    session = TriageSession(lang="ko")
    session.start()
    reply = session.handle("영어로 바꿔줘")
    assert session.lang == "en"
    assert "I'll switch to English" in reply
    assert "AI assistant" in reply


def test_switch_mid_ipss_preserves_position():
    session = TriageSession()
    _to_redflag(session)
    for _ in range(8):
        session.handle("no")
    assert session.state == State.CLASSIFY
    session.handle("weak stream and waking up at night")
    assert session.state == State.SCALE_IPSS
    session.handle("3")
    session.handle("2")
    assert session.ipss_idx == 2
    # Switch mid-scale: position and answers must survive.
    reply = session.handle("한국어로 바꿔줘")
    assert session.lang == "ko"
    assert session.ipss_idx == 2
    assert session.ipss_answers == [3, 2, None, None, None, None, None]
    assert "줄기가 끊겼다가" in reply  # 3rd IPSS question, now in Korean
    # Finish in Korean.
    for answer in ["1", "4", "3", "2", "2"]:
        session.handle(answer)
    session.handle("4")  # QoL
    assert session.state == State.SUMMARY
    expected = score_ipss([3, 2, 1, 4, 3, 2, 2], qol=4)
    scale = session.summary["scales"][0]
    assert scale["total"] == expected["total"] == 17
    assert scale["severity"] == expected["severity"] == "중등증"
    # Summary history records the switch.
    assert session.summary["history"]["language"] == "ko"


def test_switch_during_redflag_then_emergency():
    session = TriageSession()
    _to_redflag(session)
    session.handle("no")  # Q1 anuria: no
    reply = session.handle("한국어로 바꿔줘")
    assert session.lang == "ko"
    assert session.state == State.REDFLAG
    assert "옆구리" in reply  # Q2 re-asked in Korean
    reply = session.handle("옆구리가 아프고 열이 나요")
    assert session.state == State.EMERGENCY
    assert session.emergency is True
    assert "119" in reply
    assert "패혈증" in reply


def test_high_risk_fever_diabetes_en():
    session = TriageSession()
    session.start()
    session.handle("yes")  # consent
    assert session.state == State.RISKS
    session.handle("yes, diabetes")
    assert session.risk_factors == {"diabetes"}
    reply = session.handle("yes, I have a fever")
    assert session.state == State.EMERGENCY
    assert session.emergency is True
    assert "119" in reply


def test_high_risk_fever_age75_ko():
    session = TriageSession(lang="ko")
    session.start()
    session.handle("네")  # consent
    session.handle("75세 이상이에요")
    assert "age75plus" in session.risk_factors
    reply = session.handle("열이 나요")
    assert session.state == State.EMERGENCY
    assert session.emergency is True
    assert "119" in reply


def test_fever_without_risk_continues():
    session = TriageSession()
    session.start()
    session.handle("yes")
    session.handle("no")  # no risk factors
    reply = session.handle("yes")  # fever, but no risk factors
    assert session.state == State.REDFLAG
    assert session.emergency is False
    assert session.has_fever is True
    for _ in range(8):
        session.handle("no")
    assert session.state == State.CLASSIFY


def test_english_parsers():
    assert parse_yes_no("yes") is True
    assert parse_yes_no("yeah, sure") is True
    assert parse_yes_no("nope") is False
    assert parse_yes_no("no, I don't") is False
    # "no" inside "nocturia" must NOT read as no.
    assert parse_yes_no("I have nocturia") is None
    assert parse_int_in_range("three", 0, 5) == 3
    assert parse_int_in_range("five times", 0, 5) == 5
    assert parse_int_in_range("seven", 0, 5) is None  # out of range
    symptoms = map_symptoms("weak stream and waking up at night")
    assert "weak_stream" in symptoms
    assert "nocturia" in symptoms
    assert detect_language_switch("switch to Korean") == "ko"
    assert detect_language_switch("한국어로 바꿔줘") == "ko"
    assert detect_language_switch("switch to English") == "en"
    assert detect_language_switch("yes") is None
