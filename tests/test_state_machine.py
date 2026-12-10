
import sys
import os
import pytest

# Ensure src is in the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from state_machine import TriageSession, State
from llm import parse_yes_no, parse_int_in_range, llm_available
from engine import score_ipss


def _past_risks(session):
    """Answer 'no' to both risk-factor questions (Q1 factors, Q2 fever)."""
    session.handle("아니오")
    session.handle("아니오")


def test_emergency_anuria():
    session = TriageSession(lang="ko")
    session.start()
    reply = session.handle("네")
    assert session.state == State.RISKS

    _past_risks(session)
    assert session.state == State.CLASSIFY

    # Chief complaint triggers deterioration re-entry (full screen).
    reply = session.handle("네, 소변이 전혀 안 나와요")
    assert session.state == State.REDFLAG
    assert "응급 상황인지 다시 확인하겠습니다" in reply
    reply = session.handle("네, 소변이 전혀 안 나와요")
    assert session.state == State.EMERGENCY
    assert session.emergency is True
    assert "119" in reply

def test_emergency_infected_obstruction():
    session = TriageSession(lang="ko")
    session.start()
    session.handle("네")  # Consent
    _past_risks(session)
    assert session.state == State.CLASSIFY
    session.handle("아니오")  # vague chief complaint -> re-ask
    assert session.state == State.CLASSIFY
    # Flank pain + fever triggers the emergency path at classify time.
    reply = session.handle("옆구리가 아프고 열이 나요")
    assert session.state == State.EMERGENCY
    assert session.emergency is True
    assert "패혈증" in reply and "배액" in reply


def test_emergency_torsion():
    session = TriageSession(lang="ko")
    session.start()
    session.handle("네") # Consent
    _past_risks(session)
    assert session.state == State.CLASSIFY

    # Chief complaint -> scrotal group -> targeted screen asks the
    # testicular question first (no unrelated red flags first).
    session.handle("한쪽 고환이 아파요")
    assert session.state == State.REDFLAG
    reply = session.handle("갑자기 한쪽 고환이 너무 아파요")
    assert session.state == State.EMERGENCY
    assert session.emergency is True
    assert "고환" in reply and "6시간" in reply

def test_ipss_full_scenario():
    session = TriageSession(lang="ko")
    session.start()
    session.handle("예") # consent
    _past_risks(session)
    assert session.state == State.CLASSIFY

    # Main symptom -> voiding group -> targeted red-flag screen
    # (anuria, uncontrolled pain only).
    session.handle("소변 줄기가 약하고 밤에 자주 깨요")
    assert session.state == State.REDFLAG
    session.handle("아니오")  # anuria: no
    session.handle("아니오")  # uncontrolled pain: no
    assert session.state == State.SCALE_IPSS

    # IPSS questions
    ipss_answers_text = ["3", "2", "1", "4", "3", "2", "2"]
    for answer in ipss_answers_text:
        session.handle(answer)

    # QoL question
    session.handle("4")

    assert session.state == State.SUMMARY
    assert session.summary is not None

    # Scores must equal the deterministic engine computation for the
    # same answers (list form + QoL, per engine.score_ipss API).
    expected = score_ipss([3, 2, 1, 4, 3, 2, 2], qol=4)
    assert expected["total"] == 17
    assert expected["severity"] == "중등증"
    assert expected["voiding_subscore"] == 9
    assert expected["storage_subscore"] == 8

    scale = session.summary["scales"][0]
    assert scale["total"] == expected["total"]
    assert scale["severity"] == expected["severity"]
    assert scale["voiding_subscore"] == expected["voiding_subscore"]
    assert scale["storage_subscore"] == expected["storage_subscore"]
    assert scale["qol"] == 4

def test_deterioration_reentry():
    session = TriageSession(lang="ko")
    session.start()
    session.handle("네") # Consent
    _past_risks(session)
    session.handle("소변 줄기가 약해요") # CLASSIFY -> voiding -> targeted screen
    session.handle("아니오")  # anuria: no
    session.handle("아니오")  # uncontrolled pain: no

    assert session.state == State.SCALE_IPSS
    session.handle("3") # Answer one IPSS question

    reply = session.handle("갑자기 옆구리가 너무 아프고 열이 나요")
    assert session.state == State.REDFLAG
    assert "응급 상황인지 다시 확인하겠습니다" in reply

def test_oabss_chain_after_ipss():
    """Voiding + urgency -> IPSS then OABSS, then SUMMARY."""
    from engine import score_oabss
    session = TriageSession(lang="ko")
    session.start()
    session.handle("예")
    _past_risks(session)
    session.handle("소변 줄기가 약하고 갑자기 참기 힘들어요")
    assert session.state == State.REDFLAG
    session.handle("아니오")  # anuria: no
    session.handle("아니오")  # uncontrolled pain: no
    assert session.state == State.SCALE_IPSS
    for _ in range(7):
        session.handle("1")
    session.handle("3")  # QoL
    assert session.state == State.SCALE_OABSS
    for answer in ["1", "2", "3", "1"]:
        session.handle(answer)
    assert session.state == State.SUMMARY
    expected = score_oabss([1, 2, 3, 1])
    scale = session.summary["scales"][1]
    assert scale["total"] == expected["total"] == 7
    assert scale["severity"] == expected["severity"] == "중등증"
    assert scale["oab_criteria_met"] is True


def test_iief5_path_and_inactive():
    session = TriageSession(lang="ko")
    session.start()
    session.handle("예")
    _past_risks(session)
    session.handle("발기가 잘 안 돼요")
    assert session.state == State.REDFLAG
    session.handle("아니오")  # targeted REDFLAG: priapism no
    assert session.state == State.SCALE_IIEF5
    session.handle("네")  # sexually active
    for _ in range(5):
        session.handle("4")
    assert session.state == State.SUMMARY
    scale = session.summary["scales"][0]
    assert scale["total"] == 20
    assert scale["severity"] == "경증"

    inactive = TriageSession(lang="ko")
    inactive.start()
    inactive.handle("예")
    _past_risks(inactive)
    inactive.handle("발기가 잘 안 돼요")
    inactive.handle("아니오")  # targeted REDFLAG: priapism no
    inactive.handle("아니오")  # not sexually active
    assert inactive.state == State.SUMMARY
    assert inactive.summary["scales"][0]["valid"] is False


def test_rule_based_parsers():
    assert parse_yes_no("네, 맞아요") is True
    assert parse_yes_no("아니요") is False
    assert parse_yes_no("잘 모르겠어요") is None

    assert parse_int_in_range("5점", 0, 5) == 5
    assert parse_int_in_range("육", 0, 6) == 6
    assert parse_int_in_range("전혀 없음", 0, 5) == 0
    assert parse_int_in_range("열번", 0, 6) is None

def test_llm_fallback():
    # Assuming no API keys are set in the test environment
    assert llm_available() is False
    session = TriageSession()
    # This call should rely on rule-based parsing
    parsed = session.llm_client.query("네", "긍정/부정")
    assert parsed["yes_no"] is True
    assert session.llm_client.last_llm_error is None # No error because it doesn't even try
