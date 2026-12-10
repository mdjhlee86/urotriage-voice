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


@pytest.mark.parametrize("text,fever,want", [
    # Tiered febrile-UTI rule (2026-12-10): fever + urinary symptoms
    # without chills/dizziness is NOT an immediate 911 — the caller
    # gets one clarifying question first (FEBRILE_CHECK).
    ("burning and fever", False, "febrile_check"),
    ("it hurts when I pee", True, "febrile_check"),
    # Flank pain + fever stays an immediate 911 (obstructed infected
    # stone / sepsis risk).
    ("pain in my side", True, "emergency"),
])
def test_fever_combinations_stop_triage(text, fever, want):
    s = at(State.CLASSIFY, has_fever=fever)
    reply = s.handle(text)
    if want == "emergency":
        assert s.state == State.EMERGENCY
        assert "911" in reply
    else:
        assert s.state == State.FEBRILE_CHECK
        assert "911" not in reply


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


# ---------- Rebuild 2026-12-10: severity translation, tiered febrile-UTI
# guidance, chief-complaint-first screening ----------

def test_english_iief5_severity_is_english():
    s = at(State.SCALE_IIEF5, is_sexually_active=True, category="erectile")
    for a in "22322":
        reply = s.handle(a)
    assert "11, moderate" in reply


def test_english_severity_all_scales():
    """No Korean severity string may leak into an English reply or
    summary page: audit every severity the engine can emit."""
    from engine import score_ipss, score_oabss, score_iief5
    from state_machine import SEVERITY_EN
    severities = {
        score_ipss([0] * 7, qol=0)["severity"],       # 0: 경증
        score_ipss([2] * 7, qol=0)["severity"],       # 14: 중등증
        score_ipss([5] * 7, qol=0)["severity"],       # 35: 중증
        score_oabss([0, 0, 0, 0])["severity"],        # 0: 경증
        score_oabss([2, 3, 1, 0])["severity"],        # 6: 중등증
        score_oabss([2, 3, 5, 5])["severity"],        # 15: 중증
        score_iief5([5, 5, 5, 5, 5])["severity"],     # 25: 정상
        score_iief5([4, 4, 4, 4, 4])["severity"],     # 20: 경증
        score_iief5([3, 3, 3, 3, 3])["severity"],     # 15: 경도-중등도
        score_iief5([2, 2, 3, 2, 2])["severity"],     # 11: 중등도
        score_iief5([1, 1, 1, 1, 1])["severity"],     # 5: 중증
    }
    assert severities == {"정상", "경증", "경도-중등도", "중등증", "중등도", "중증"}
    assert severities <= set(SEVERITY_EN), (
        "untranslated severities: %s" % (severities - set(SEVERITY_EN),))


def test_febrile_uti_tiered_no_chills_same_day_clinic():
    """Fever + dysuria, no chills/dizziness: FEBRILE_CHECK, then a
    'no' continues to the infection screen and same-day clinic
    guidance (no 911 anywhere)."""
    s = at(State.CLASSIFY, has_fever=True)
    reply = s.handle("it burns when I urinate")
    assert s.state == State.FEBRILE_CHECK
    assert "911" not in reply
    reply = s.handle("no")
    assert s.state == State.REDFLAG
    s.handle("no")  # flank_fever: no
    reply = s.handle("no")  # uncontrolled pain: no -> infection summary
    assert s.state == State.SUMMARY
    assert s.emergency is False
    # Same-day clinic is the primary guidance; 911 appears only as a
    # conditional escalation ("if you develop shaking chills..."), not
    # as the immediate instruction.
    assert "see a clinic today" in reply
    assert not reply.startswith("Please call 911")


def test_febrile_uti_with_chills_is_911():
    s = at(State.CLASSIFY, has_fever=True)
    s.handle("it burns when I urinate")
    assert s.state == State.FEBRILE_CHECK
    reply = s.handle("I have shaking chills")
    assert s.state == State.EMERGENCY
    assert "911" in reply


def test_febrile_uti_with_dizziness_is_911():
    s = at(State.CLASSIFY, has_fever=True)
    s.handle("it burns when I urinate")
    assert s.state == State.FEBRILE_CHECK
    reply = s.handle("I feel dizzy")
    assert s.state == State.EMERGENCY
    assert "911" in reply


def test_febrile_uti_ambiguous_twice_continues_to_screen():
    """An ambiguous febrile-check answer is re-asked once; a second
    ambiguous answer continues to the infection screen (same-day
    clinic), it does not strand the caller."""
    s = at(State.CLASSIFY, has_fever=True)
    s.handle("it burns when I urinate")
    assert s.state == State.FEBRILE_CHECK
    reply = s.handle("I don't know")
    assert s.state == State.FEBRILE_CHECK
    reply = s.handle("not sure")
    assert s.state == State.REDFLAG


def test_stone_complaint_skips_unrelated_red_flags():
    """(a) A stone complaint asks flank-pain/fever but skips the
    priapism / testicular questions."""
    s = at(State.CLASSIFY)
    reply = s.handle("pain in my side")
    assert s.state == State.REDFLAG
    assert s.red_flag_list == ["flank_fever", "anuria", "uncontrolled_pain"]
    assert "side" in reply
    s.handle("no")  # flank_fever: no
    s.handle("no")  # anuria: no
    reply = s.handle("no")  # uncontrolled pain: no -> stone summary
    assert s.state == State.SUMMARY
    assert "Suspected urinary stone" in reply


def test_vague_complaint_gets_full_screen():
    """(b) A vague complaint still gets all 8 red-flag questions."""
    s = at(State.CLASSIFY)
    s.handle("something feels odd")  # re-ask
    reply = s.handle("I don't know")  # vague again -> full screen
    assert s.state == State.REDFLAG
    assert len(s.red_flag_list) == 8


def test_multi_group_complaint_gets_full_screen():
    """Complaints spanning two symptom groups get the full screen."""
    s = at(State.CLASSIFY)
    s.handle("flank pain and hematuria")
    assert s.state == State.REDFLAG
    assert len(s.red_flag_list) == 8


def test_emergency_detection_not_weakened_by_targeting():
    """(c) Targeted screens still catch emergencies: a stone caller
    who answers yes to the flank-fever question gets 911."""
    s = at(State.CLASSIFY)
    s.handle("pain in my side")
    assert s.red_flag_list == ["flank_fever", "anuria", "uncontrolled_pain"]
    reply = s.handle("yes, I have side pain and fever")
    assert s.state == State.EMERGENCY
    assert "911" in reply


def test_summary_page_renders_english_iief5_severity():
    """The summary page renders 'moderate' (not '중등도') for an
    English IIEF-5 total of 11."""
    from summary_page import render_summary_html
    s = TriageSession(lang="en")
    s.start()
    s.handle("yes")
    s.handle("no")  # risk Q1
    s.handle("no")  # risk Q2
    s.handle("difficulty with erections")
    assert s.state == State.REDFLAG
    s.handle("no")  # targeted red flag: priapism no
    s.handle("yes")  # sexually active
    for a in "22322":
        reply = s.handle(a)
    assert s.state == State.SUMMARY
    html = render_summary_html({"summary": s.summary})
    assert "moderate" in html
    assert "중등도" not in html
