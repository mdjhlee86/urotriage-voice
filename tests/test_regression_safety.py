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


@pytest.mark.parametrize("text,fever,expected_state", [
    # Febrile UTI is tiered (2026-12-10): fever + dysuria asks ONE
    # escalation question first instead of going straight to 911.
    ("burning and fever", False, State.FEBRILE_CHECK),
    ("it hurts when I pee", True, State.FEBRILE_CHECK),
    # Fever + flank pain is still an immediate emergency (flank_fever).
    ("pain in my side", True, State.EMERGENCY),
])
def test_fever_combinations_stop_triage(text, fever, expected_state):
    s = at(State.CLASSIFY, has_fever=fever)
    s.handle(text)
    assert s.state == expected_state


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


@pytest.mark.parametrize("text", ["Yes", "yes", "네"])
def test_consent_explicit_yes_proceeds(text):
    s = at(State.START)
    s.handle(text)
    assert s.state == State.RISKS


@pytest.mark.parametrize("text", ["No", "No.", "I don't want to",
                                  "아니오", "안 할래요"])
def test_consent_explicit_no_ends_immediately(text):
    s = at(State.START)
    reply = s.handle(text)
    assert s.state == State.END
    assert "clinic" in reply or "병원" in reply


def test_consent_ambiguous_reasks_twice_then_ends():
    """Real call CA0b5dca7a4188f723e29d93b1acb015bc: "Hello?" at consent
    ended the call after 25s. Ambiguous input must re-ask TWICE, and
    only end politely on the third ambiguous reply (real call
    CA8b40d57f0c210bb1d62decd556cd0890 was cut off after two "Hello?"s
    under the old one-re-ask rule)."""
    s = at(State.START)
    reply = s.handle("Hello?")
    assert s.state == State.START
    assert "didn't catch" in reply
    reply = s.handle("Hello?")
    assert s.state == State.START
    assert "didn't catch" in reply
    reply = s.handle("Hello?")
    assert s.state == State.END
    assert "clinic" in reply


def test_consent_llm_no_on_ambiguous_does_not_end():
    """The LLM verdict for "Hello?" was "no" on the real call. An LLM
    "no" on an ambiguous utterance must never end the call."""
    s = at(State.START)
    s.llm_client.query = lambda *a, **k: {"yes_no": False}
    reply = s.handle("Hello?")
    assert s.state == State.START
    assert "didn't catch" in reply
    # Second ambiguous reply still re-asks (two-re-ask budget).
    s.handle("Hello?")
    assert s.state == State.START
    # Third ambiguous reply ends it.
    s.handle("Hello?")
    assert s.state == State.END


def test_english_iief5_severity_is_english():
    """Run 693a24a4e89e spoke 'IIEF-5 total 11, 중등도' in an English
    call: SEVERITY_EN lacked the IIEF-5 '중등도' key, so the Korean
    string leaked into English speech. '22322' = IIEF-5 total 11."""
    s = at(State.SCALE_IIEF5, is_sexually_active=True, category="erectile")
    reply = ""
    for digit in "22322":
        reply = s.handle(digit)
    assert "11, moderate" in reply
    assert "중등도" not in reply


def test_english_summary_page_renders_moderate_not_korean():
    """Same leak on the English summary page (summary_page.SEVERITY_EN
    and the stored Korean disclaimer)."""
    from summary_page import render_summary_html
    s = TriageSession(lang="en")
    s.start()
    s.handle("yes")
    s.handle("no")  # risk Q1
    s.handle("no")  # risk Q2
    s.handle("I have difficulty getting and keeping an erection.")
    s.handle("no")  # targeted red flag: priapism
    s.handle("no")  # targeted red flag: perineal sepsis
    s.handle("yes")  # sexually active
    for digit in "22322":
        s.handle(digit)
    assert s.state == State.SUMMARY
    html = render_summary_html({
        "sessionId": "test-iief5",
        "summary": s.summary,
        "transcript": s.transcript,
        "emergency": s.emergency,
        "ended_at": "2026-12-10T00:00:00+00:00",
    })
    assert "moderate" in html
    assert "중등도" not in html
    assert "이 요약은" not in html


# ---------- febrile-UTI tiered guidance (2026-12-10) ----------

def _to_febrile_check(lang="en"):
    """Consent yes, no risk factors, fever yes, then a dysuria complaint
    -> FEBRILE_CHECK. Returns the session."""
    s = TriageSession(lang=lang)
    s.start()
    s.handle("yes" if lang == "en" else "네")
    s.handle("no" if lang == "en" else "아니오")  # risk Q1
    s.handle("yes" if lang == "en" else "네")    # risk Q2: fever
    s.handle("It burns when I urinate, and I have a fever.")
    assert s.state == State.FEBRILE_CHECK
    return s


def test_febrile_uti_alone_gets_same_day_guidance_not_911():
    s = _to_febrile_check()
    reply = s.handle("No")
    assert s.state == State.SUMMARY
    assert not s.emergency
    assert "same-day" in reply
    # The guidance names 911 only as a conditional escalation ("if you
    # develop ..."), never as the instruction itself.
    assert not reply.startswith("Please call 911")
    assert "summary" in reply.lower()


def test_febrile_uti_plus_vomiting_escalates_to_911():
    s = _to_febrile_check()
    reply = s.handle("Yes, I vomited")
    assert s.state == State.EMERGENCY
    assert s.emergency
    assert "911" in reply


def test_febrile_uti_plus_dizziness_escalates_to_911():
    s = _to_febrile_check()
    reply = s.handle("I feel dizzy")
    assert s.state == State.EMERGENCY
    assert "911" in reply


def test_febrile_check_unclear_twice_escalates_safe_side():
    s = _to_febrile_check()
    reply = s.handle("I don't know")
    assert s.state == State.FEBRILE_CHECK
    assert "yes or no" in reply
    reply = s.handle("maybe")
    assert s.state == State.EMERGENCY
    assert "911" in reply


# ---------- chief complaint first (2026-12-10) ----------

def _past_consent_and_risks(s, fever=False):
    s.start()
    s.handle("yes")
    s.handle("no")  # risk Q1
    s.handle("yes" if fever else "no")  # risk Q2
    assert s.state == State.REDFLAG


def test_anuria_complaint_reaches_911_fast():
    """Anuria as the chief complaint must reach 911 guidance within a
    small number of turns — no 8-question battery first."""
    s = TriageSession(lang="en")
    _past_consent_and_risks(s)
    reply = s.handle("I cannot pass urine at all")
    assert s.state == State.EMERGENCY
    assert s.emergency
    assert "911" in reply
    assert len([t for t in s.transcript if t["role"] == "user"]) == 4


def test_flank_pain_with_fever_reaches_emergency_at_complaint():
    s = TriageSession(lang="en")
    _past_consent_and_risks(s, fever=True)
    reply = s.handle("I have pain in my side")
    assert s.state == State.EMERGENCY
    assert "911" in reply
    assert "sepsis" in reply


def test_voiding_complaint_asks_only_related_red_flags():
    s = TriageSession(lang="en")
    _past_consent_and_risks(s)
    reply = s.handle("weak stream and waking up at night")
    assert "unable to pass urine" in reply  # anuria (1 of 2)
    reply = s.handle("no")
    assert "cannot control" in reply or "vomiting" in reply  # (2 of 2)
    reply = s.handle("no")
    assert s.state == State.SCALE_IPSS
    assert "emptying your bladder" in reply


def test_erectile_complaint_asks_only_related_red_flags():
    s = TriageSession(lang="en")
    _past_consent_and_risks(s)
    reply = s.handle("I have difficulty getting and keeping an erection.")
    assert "erection lasted more than 4 hours" in reply  # priapism
    reply = s.handle("no")
    assert "perineum" in reply  # perineal sepsis
    reply = s.handle("no")
    assert s.state == State.SCALE_IIEF5
    assert "sexually active" in reply


def test_vague_complaint_falls_back_to_full_battery():
    s = TriageSession(lang="en")
    _past_consent_and_risks(s)
    reply = s.handle("something feels odd")
    assert s.state == State.REDFLAG
    assert "unable to pass urine" in reply  # full battery, Q1
    for _ in range(8):
        reply = s.handle("no")
    assert s.state == State.CLASSIFY
    reply = s.handle("weak stream and waking up at night")
    assert s.state == State.SCALE_IPSS


def test_sudden_testicular_pain_complaint_is_emergency():
    s = TriageSession(lang="en")
    _past_consent_and_risks(s)
    reply = s.handle("sudden pain in one testicle")
    assert s.state == State.EMERGENCY
    assert "911" in reply
    assert "6 hours" in reply


def test_plain_testicular_pain_goes_to_scrotal_not_911():
    """Non-sudden testicular pain is classified scrotal; the targeted
    battery then asks the suddenness question."""
    s = TriageSession(lang="en")
    _past_consent_and_risks(s)
    reply = s.handle("my testicle hurts")
    assert not s.emergency
    assert s.category == "scrotal"
    assert "testicle" in reply  # targeted battery: sudden-pain question
    reply = s.handle("no")
    assert "perineum" in reply
    reply = s.handle("no")
    assert s.state == State.SUMMARY
    assert "Testicular pain" in reply


def test_empty_ai_reply_is_not_recorded_in_transcript():
    """Real calls CA0b5dca... and CA8b40d5... both recorded a phantom
    AI turn with text "" after the goodbye. Empty AI replies must
    never appear in the transcript."""
    s = at(State.START)
    s.handle("No")  # explicit refusal -> END with decline reply
    assert s.state == State.END
    n_turns = len(s.transcript)
    s.handle("Hello?")  # _handle_end returns ""
    assert len(s.transcript) == n_turns + 1  # only the user turn
    assert all(t["text"].strip() for t in s.transcript
               if t["role"] == "ai")
