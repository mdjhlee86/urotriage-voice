"""UroTriage Voice — deterministic conversation state machine.

Safety rules (code-only, LLM can never override):
- Red-flag screening answers are decided here, from engine.RED_FLAGS /
  engine.screen_red_flags semantics (any YES -> EMERGENCY).
- Scale scoring is done ONLY by engine.score_ipss / score_oabss /
  score_iief5. The LLM (or the rule parser) only maps a free-form
  utterance to an option index; it never computes a score.
- The word "diagnosis" is never used for a conclusion; only
  "classification / summary / guidance".

Bilingual: English is the default language (lang="en"). The user can
switch at any time ("switch to Korean" / "한국어로 바꿔줘" and back).
Switching preserves the state and all recorded answers; the current
question is simply re-asked in the new language. Scale questions use
the validated wording in each language (Korean wording is verbatim
from the stage-1 validated version).

Conversation model: every handler receives the user's answer to the
question that was just asked. ``_ask_*`` helpers return the next
question without consuming input. Indexes count ANSWERS RECORDED so
far, so the first user answer is never swallowed.
"""
import re
import sys
import uuid

try:
    from engine import (
        RED_FLAGS, EMERGENCY_REASONS, EMERGENCY_REASONS_EN, IPSS_ITEMS,
        OABSS_MAX, STONE_OPTIONS, STONE_OPTIONS_EN, HIGH_RISK,
        classify, urgent_flag, recommended_scales, score_ipss, score_oabss, score_iief5,
        build_summary, CATEGORIES,
    )
    import llm
except ImportError:  # `python3 src/state_machine.py` from the repo root
    sys.path.append('src')
    from engine import (
        RED_FLAGS, EMERGENCY_REASONS, EMERGENCY_REASONS_EN, IPSS_ITEMS,
        OABSS_MAX, STONE_OPTIONS, STONE_OPTIONS_EN, HIGH_RISK,
        classify, urgent_flag, recommended_scales, score_ipss, score_oabss, score_iief5,
        build_summary, CATEGORIES,
    )
    import llm

# Relate graph (plan v3). Guarded: if relate is unavailable
# the state machine keeps working on the deterministic code.
try:
    from relate_store import get_runtime_store
except ImportError:
    get_runtime_store = None

from enum import Enum, auto


class State(Enum):
    START = auto()
    RISKS = auto()
    REDFLAG = auto()
    CLASSIFY = auto()
    FEBRILE_CHECK = auto()
    SCALE_IPSS = auto()
    SCALE_OABSS = auto()
    SCALE_IIEF5 = auto()
    STONE_INFO = auto()
    INFECTION_INFO = auto()
    SUMMARY = auto()
    EMERGENCY = auto()
    END = auto()


# Chief-complaint-first screening (2026-12-10): the chief complaint is
# asked FIRST (inside REDFLAG state, before any red-flag question) and
# only the red flags related to that complaint are asked, in RED_FLAGS
# order. A vague / unstated complaint falls back to the full 8-question
# battery. An "anuria" complaint goes straight to the emergency path
# (see _evaluate_complaint); it is not a battery item.
COMPLAINT_FLAGS = {
    "flank_pain": ("flank_fever", "anuria", "uncontrolled_pain"),
    "stone_history": ("flank_fever", "anuria", "uncontrolled_pain"),
    "dysuria": ("flank_fever", "anuria", "uncontrolled_pain"),
    "hematuria": ("clot_retention", "anuria", "flank_fever"),
    "testicular_pain": ("testicular_pain", "perineal_sepsis"),
    "erectile_difficulty": ("priapism", "perineal_sepsis"),
    "fever": ("flank_fever", "anuria", "uncontrolled_pain"),
}
VOIDING_SYMPTOMS = ("weak_stream", "residual", "nocturia", "frequency",
                    "urgency", "intermittency", "straining")


def _targeted_flag_indices(symptoms: set):
    """Flag indices (into RED_FLAGS) relevant to these symptoms, in
    RED_FLAGS order. None means: fall back to the full battery."""
    wanted = set()
    for s in symptoms:
        if s in COMPLAINT_FLAGS:
            wanted.update(COMPLAINT_FLAGS[s])
        elif s in VOIDING_SYMPTOMS:
            wanted.update(("anuria", "uncontrolled_pain"))
    ids = [i for i, (fid, _) in enumerate(RED_FLAGS) if fid in wanted]
    return ids or None


# Per-flag "the user describes this symptom as present" keyword groups.
# Used only when the answer is not a plain yes/no: a caller who answers
# a red-flag question with a symptom description ("갑자기 한쪽 고환이
# 너무 아파요") counts as YES for that question. A plain "아니오" always
# wins over keywords (checked first in _handle_redflag).
def _flag_affirmed(flag_id: str, text: str) -> bool:
    t = text.lower()
    if flag_id == "anuria":
        return any(k in t for k in ("안 나와", "전혀 안", "소변이 안",
                                    "can't urinate", "cannot urinate",
                                    "cannot pass urine", "can't pass urine",
                                    "unable to pass urine",
                                    "not passing urine",
                                    "no urine", "not coming out"))
    if flag_id == "flank_fever":
        return (("옆구리" in t or "flank" in t or "side" in t)
                and any(k in t for k in ("열", "오한", "춥", "fever", "chills")))
    if flag_id == "testicular_pain":
        return (("고환" in t or "testicle" in t)
                and any(k in t for k in ("아파", "아프", "통증", "pain", "hurt", "ache")))
    if flag_id == "priapism":
        return (("발기" in t or "erection" in t)
                and any(k in t for k in ("시간", "지속", "안 가라앉", "안 풀려",
                                         "hours", "last", "won't go", "not going down")))
    if flag_id == "perineal_sepsis":
        return (("회음" in t or "음낭" in t or "perineum" in t or "scrotum" in t)
                and any(k in t for k in ("아파", "아프", "부었", "열",
                                         "pain", "hurt", "swollen", "fever")))
    if flag_id == "clot_retention":
        return (("혈뇨" in t or "피" in t or "blood" in t or "hematuria" in t)
                and any(k in t for k in ("막혔", "안 나와", "덩어리",
                                         "blocked", "clot", "not coming")))
    if flag_id == "neuro_signs":
        return any(k in t for k in ("다리 힘", "감각이 없", "감각 저하",
                                    "대변 조절", "대변을 못",
                                    "legs weak", "weak legs", "numb", "bowel"))
    if flag_id == "uncontrolled_pain":
        return any(k in t for k in ("조절 안", "너무 아파", "너무 아프",
                                    "토했", "구토", "계속 토",
                                    "can't control", "too much pain",
                                    "unbearable", "vomit", "throwing up"))
    return False


# Deterioration signals: checked before normal handling in every state
# EXCEPT REDFLAG (there the utterance IS the screening answer) and
# START/EMERGENCY/END. Stems are used ("너무 아프") so inflections
# ("너무 아프고") still match. Matching is case-insensitive (lower() is
# a no-op for Hangul).
DETERIORATION_KEYWORDS = (
    "119", "응급", "전혀 안 나와", "소변이 안 나와", "아파 죽겠",
    "피가", "혈뇨", "토했", "구토", "숨이", "의식", "쓰러졌",
    "갑자기 심해", "갑자기 아파", "sudden pain", "너무 아파", "너무 아프",
    "emergency", "can't urinate", "cannot urinate", "bleeding",
    "blood in urine", "vomit", "vomiting", "can't breathe",
    "passed out", "collapsed", "unconscious",
    "too much pain", "severe pain",
)

# High-risk factors asked before red-flag screening (DESIGN.md §1):
# diabetes / immunocompromised / single kidney / pregnant / age 75+.
RISK_FACTOR_KEYWORDS = {
    "diabetes": ("diabetes", "당뇨"),
    "immunocompromised": ("immune", "immunocompromised", "weakened immune", "면역"),
    "single_kidney": ("single kidney", "only one kidney", "신장이 하나", "신장 하나"),
    "pregnant": ("pregnant", "임신"),
    "age75plus": ("75", "75세", "age 75"),
}
_AGE_RE = re.compile(r"(\d+)\s*(세|살|years?\s*old|y\.?o\.?)")
_FEVER_WORDS = ("열", "오한", "발열", "fever", "chills", "temperature")
_FEVER_NEGATIONS = ("없", "안 나", "no fever", "don't have", "do not have",
                    "no temperature")


def _fever_affirmed(text: str) -> bool:
    """Descriptive fever answer ("열이 나요") counts as yes; a negation
    ("열이 없어요") counts as no. Checked only when a fever word is
    present at all (see _handle_risk_q2)."""
    t = text.lower()
    if any(k in t for k in _FEVER_NEGATIONS):
        return False
    return any(k in t for k in _FEVER_WORDS)


def _parse_risk_factors(text: str) -> set:
    """Risk factors named in a free-form answer. An explicit age of 75+
    counts as age75plus even when the number is not literally 75."""
    t = text.lower()
    found = set()
    for factor, keywords in RISK_FACTOR_KEYWORDS.items():
        if any(k in t for k in keywords):
            found.add(factor)
    m = _AGE_RE.search(t)
    if m and int(m.group(1)) >= 75:
        found.add("age75plus")
    return found


# --- Validated scale wording (Korean: verbatim from stage 1) ---
IPSS_QUESTIONS = [
    "소변을 보고 난 후에도 소변이 남아 있는 느낌이 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
    "소변을 보고 2시간 이내에 다시 소변을 보고 싶은 느낌이 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
    "소변을 보는 도중에 줄기가 끊겼다가 다시 이어지는 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
    "소변을 참기 어려운 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
    "소변 줄기가 약하다고 느낀 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
    "소변을 볼 때 힘을 주어야 하는 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
    "잠자는 동안 소변을 보기 위해 몇 번이나 일어납니까? 0 전혀 없음부터 5번 이상까지 숫자로 답해 주세요.",
]
QOL_QUESTION = "지금 증상 때문에 느끼는 불편함을 0부터 6까지 숫자로 말씀해 주세요. 0은 만족, 6은 매우 불만족입니다."

# (question, max) — OABSS maxima from engine.OABSS_MAX = [2, 3, 5, 5]
OABSS_QUESTIONS = [
    ("낮에 소변을 몇 번 보십니까? 0은 7번 이하, 1은 8번에서 14번, 2는 15번 이상입니다.", 2),
    ("밤에 소변 때문에 몇 번 일어나십니까? 0은 0번, 1은 1번, 2는 2번, 3은 3번 이상입니다.", 3),
    ("갑자기 소변이 마려워 참기 힘든 적이 얼마나 자주 있습니까? 0 전혀 없음, 1 일주일에 한 번 미만, 2 일주일에 한 번 이상, 3 하루 한 번 정도, 4 하루 2에서 4번, 5 하루 5번 이상 중 번호로 답해 주세요.", 5),
    ("참지 못하고 소변이 새는 적이 얼마나 자주 있습니까? 0 전혀 없음, 1 일주일에 한 번 미만, 2 일주일에 한 번 이상, 3 하루 한 번 정도, 4 하루 2에서 4번, 5 하루 5번 이상 중 번호로 답해 주세요.", 5),
]

IIEF5_QUESTIONS = [
    "발기에 대한 자신감이 어느 정도입니까? 1 매우 낮음부터 5 매우 높음까지 숫자로 답해 주세요.",
    "발기가 삽입할 수 있을 만큼 단단했던 적이 얼마나 자주 있습니까? 1 거의 전혀부터 5 거의 항상까지 숫자로 답해 주세요.",
    "성관계 중에 발기를 유지할 수 있었습니까? 1 거의 전혀부터 5 거의 항상까지 숫자로 답해 주세요.",
    "성관계를 끝까지 마치는 것이 얼마나 어려웠습니까? 1 매우 어려움부터 5 전혀 어렵지 않음까지 숫자로 답해 주세요.",
    "성생활에 대한 만족도는 어느 정도입니까? 1 매우 불만족부터 5 매우 만족까지 숫자로 답해 주세요.",
]

IPSS_ITEM_NAMES_EN = ["incomplete emptying", "frequency", "intermittency",
                      "urgency", "weak stream", "straining", "nocturia"]
SEVERITY_EN = {"경증": "mild", "중등증": "moderate", "중증": "severe",
               "정상": "normal", "경도-중등도": "mild-to-moderate",
               "중등도": "moderate"}


# All user-facing strings. Korean strings are verbatim from stage 1.
STRINGS = {
    "en": {
        "greeting": "Hello. This is an AI assistant that helps organize your urinary symptoms. This guidance does not replace a diagnosis. Would you like to continue?",
        "consent_reask": "Sorry, I didn't catch that. This is an AI assistant that helps organize your urinary symptoms. Would you like to continue? Please answer yes or no.",
        "decline": "Understood. If you are worried about your symptoms, please consult a nearby clinic. Have a good day.",
        "red_flag_q_suffix": " Please answer yes or no.",
        "red_flag_qs": [
            "Are you unable to pass urine at all?",
            "Do you have pain in your side together with fever or chills?",
            "Do you have sudden pain in one testicle?",
            "Has an erection lasted more than 4 hours?",
            "Do you have severe pain or swelling in the perineum or scrotum together with fever?",
            "Is your urine blocked by blood clots?",
            "Do you have weakness in your legs, numbness in the perineum, or trouble controlling bowel movements?",
            "Do you have pain you cannot control, or repeated vomiting?",
        ],
        "risk_q1": "Before we begin, do any of these apply to you: diabetes, a weakened immune system, only one kidney, pregnancy, or age 75 or older? Please answer yes or no — and tell me which ones if yes.",
        "risk_q2": "Do you have a fever or chills? Please answer yes or no.",
        "risk_clarify": "Which ones apply? Please tell me.",
        "classify_prompt": "Please tell me your most bothersome symptom. For example, a weak urine stream, pain in your side, pain when urinating, or difficulty with erections.",
        "reask_cutoff": "Sorry, let me repeat the question: ",
        "no_response_reask": "Sorry, I didn't hear your answer. Let me ask again: ",
        "no_response_end": "It seems I cannot hear you. If you are worried about your symptoms, please visit a nearby clinic or call your doctor. Goodbye.",
        "febrile_check": "You have urinary symptoms with a fever. Do you also have any of these: shaking chills, dizziness, vomiting, severe pain in your side, being unable to pass urine, or confusion? Please answer yes or no.",
        "febrile_check_reask": "Please answer yes or no. Do you have shaking chills, dizziness, vomiting, severe pain in your side, inability to pass urine, or confusion?",
        "same_day_guidance": "Your urinary symptoms with fever need a clinician today. Please book a same-day visit at a nearby clinic or urgent care. If you develop shaking chills, vomiting, severe pain in your side, inability to pass urine, or confusion, call 911 right away or go to the emergency room.",
        "ipss_qs": [
            "Over the past month, how often have you had a sensation of not emptying your bladder completely after you finished urinating? Answer with a number from 0, not at all, to 5, almost always.",
            "Over the past month, how often have you had to urinate again less than two hours after you finished urinating? 0 not at all to 5 almost always.",
            "Over the past month, how often have you found you stopped and started again several times when you urinated? 0 not at all to 5 almost always.",
            "Over the past month, how often have you found it difficult to postpone urination? 0 not at all to 5 almost always.",
            "Over the past month, how often have you had a weak urinary stream? 0 not at all to 5 almost always.",
            "Over the past month, how often have you had to push or strain to begin urination? 0 not at all to 5 almost always.",
            "Over the past month, how many times did you most typically get up to urinate from the time you went to bed at night until the time you got up in the morning? 0 none to 5 five or more times.",
        ],
        "qol_q": "How would you feel if you were to spend the rest of your life with your urinary condition just the way it is now? 0 delighted to 6 terrible.",
        "oabss_qs": [
            "How many times do you typically urinate from waking in the morning to sleeping at night? 0 is 7 or fewer, 1 is 8 to 14, 2 is 15 or more.",
            "How many times do you typically wake up to urinate from sleeping at night to waking in the morning? 0 is none, 1 is once, 2 is twice, 3 is three or more times.",
            "How often do you have a sudden desire to urinate, which is difficult to defer? 0 not at all, 1 less than once a week, 2 once a week or more, 3 about once a day, 4 two to four times a day, 5 five times a day or more. Say the option number.",
            "How often do you leak urine because you cannot defer the sudden desire to urinate? 0 not at all, 1 less than once a week, 2 once a week or more, 3 about once a day, 4 two to four times a day, 5 five times a day or more. Say the option number.",
        ],
        "iief5_qs": [
            "How do you rate your confidence that you could get and keep an erection? 1 very low to 5 very high.",
            "When you had erections with sexual stimulation, how often were your erections hard enough for penetration? 1 almost never to 5 almost always.",
            "During intercourse, how often were you able to maintain your erection after you had penetrated your partner? 1 almost never to 5 almost always.",
            "During intercourse, how difficult was it to maintain your erection to completion of intercourse? 1 extremely difficult to 5 not difficult.",
            "When you attempted intercourse, how often was it satisfactory for you? 1 almost never to 5 almost always.",
        ],
        "iief5_gate": "Have you been sexually active in the last 6 months? Please answer yes or no.",
        "emergency_prefix": "Please call 911 right away or go to the emergency room. ",
        "emergency_suffix": " If you need help, please let me know.",
        "deterioration_reentry": "Your symptoms seem to have suddenly worsened. I will check again whether this is an emergency. ",
        "summary_intro": "Let me summarize. Your category is {category}. ",
        "route_explanation_intro": "How this route was chosen:",
        "summary_categories": {
            "voiding": "Voiding dysfunction", "stone": "Suspected urinary stone",
            "infection": "Suspected urinary infection",
            "erectile": "Erectile problem", "other": "Other",
            "hematuria": "Blood in urine (needs work-up)",
            "scrotal": "Testicular pain",
        },
        "summary_ipss": "IPSS total {total}, {severity}, voiding subscore {v}, storage subscore {s}.",
        "summary_qol": "Quality of life score is {qol}.",
        "summary_oabss": "OABSS total {total}, {severity}.",
        "summary_iief5": "IIEF-5 total {total}, {severity}.",
        "iief5_inactive": "There has been no sexual activity, so a score cannot be calculated.",
        "missing_items": "Unanswered items: {names}.",
        "reask_number": "Please answer again with a number from {lo} to {hi}.",
        "restart": "I see. Please tell me your most bothersome symptom again.",
        "summary_confirm_reask": "Please answer yes or no. Shall I make a summary sheet from this?",
        "infection_info": "Please drink enough water, and do not delay care if you have symptoms. If you develop a fever or the pain gets severe, go to the emergency room right away.",
        "hematuria_info": "Blood in the urine needs a urology check even if it is painless or stops, to rule out causes including tumors. Please book a visit soon.",
        "scrotal_info": "Testicular pain should be examined today. If it started suddenly or is severe, go to the emergency room now.",
        "other_category_info": "I have organized your symptoms. You need guidance for a clinic visit.",
        "switch_to_ko": "한국어로 바꾸겠습니다. ",
        "switch_to_en": "I'll switch to English. ",
        "summary_outro": "This summary is for organizing information before your visit and does not replace a diagnosis. Shall I make a summary sheet from this? Please answer yes or no.",
        "stone_info_prefix": "Stone size and location must be confirmed by testing, and the choice depends on the size.",
    },
    "ko": {
        "greeting": "안녕하세요. 비뇨기 증상을 정리해 드리는 AI 안내입니다. 이 안내는 진단을 대체하지 않습니다. 계속하시겠습니까?",
        "consent_reask": "죄송합니다, 잘 듣지 못했습니다. 비뇨기 증상을 정리해 드리는 AI 안내입니다. 계속하시겠습니까? 예 또는 아니오로 답해 주세요.",
        "decline": "이해했습니다. 증상이 걱정되시면 가까운 병원에서 상담을 받아보세요. 좋은 하루 보내세요.",
        "red_flag_q_suffix": " 예 또는 아니오로 답해 주세요.",
        "red_flag_qs": [q for _, q in RED_FLAGS],
        "risk_q1": "시작하기 전에, 다음 중 해당하는 것이 있습니까? 당뇨, 면역저하, 신장 하나, 임신, 75세 이상. 예 또는 아니오로 답해 주시고, 해당하면 어떤 것인지 말씀해 주세요.",
        "risk_q2": "열이나 오한이 있습니까? 예 또는 아니오로 답해 주세요.",
        "risk_clarify": "어떤 것에 해당하십니까? 말씀해 주세요.",
        "classify_prompt": "가장 불편한 증상을 말씀해 주세요. 예를 들어 소변 줄기가 약하다, 옆구리가 아프다, 소변 볼 때 아프다, 발기가 잘 안 된다.",
        "reask_cutoff": "죄송합니다, 질문을 다시 말씀드리겠습니다: ",
        "no_response_reask": "죄송합니다, 답변을 듣지 못했습니다. 다시 여쭙겠습니다: ",
        "no_response_end": "연결이 잘 안 되는 것 같습니다. 증상이 걱정되시면 가까운 병원에 방문하시거나 주치의에게 연락해 주세요. 좋은 하루 보내세요.",
        "febrile_check": "발열을 동반한 배뇨 증상이 있으시네요. 혹시 다음 중 해당하는 것이 있습니까? 심하게 떨리는 오한, 어지럼증, 구토, 심한 옆구리 통증, 소변을 볼 수 없음, 의식 혼미. 예 또는 아니오로 답해 주세요.",
        "febrile_check_reask": "예 또는 아니오로 답해 주세요. 심하게 떨리는 오한, 어지럼증, 구토, 심한 옆구리 통증, 소변을 볼 수 없음, 의식 혼미 중 해당하는 것이 있습니까?",
        "same_day_guidance": "발열을 동반한 배뇨 증상은 오늘 안에 진료를 받아야 합니다. 가까운 병원이나 응급진료소에서 당일 진료를 받으세요. 심하게 떨리는 오한, 구토, 심한 옆구리 통증, 소변을 볼 수 없거나 의식이 흐려지면 바로 119에 전화하거나 응급실로 가세요.",
        "ipss_qs": IPSS_QUESTIONS,
        "qol_q": QOL_QUESTION,
        "oabss_qs": [q for q, _ in OABSS_QUESTIONS],
        "iief5_qs": IIEF5_QUESTIONS,
        "iief5_gate": "최근 6개월간 성생활을 하셨습니까? 예 또는 아니오로 답해 주세요.",
        "emergency_prefix": "지금 바로 119에 전화하거나 응급실로 가세요. ",
        "emergency_suffix": " 도움이 필요하시면 말씀해 주세요.",
        "deterioration_reentry": "증상이 갑자기 나빠지셨군요. 응급 상황인지 다시 확인하겠습니다. ",
        "summary_intro": "정리해 드릴게요. 분류는 {category}입니다. ",
        "route_explanation_intro": "이 경로가 선택된 과정:",
        "summary_categories": CATEGORIES,
        "summary_ipss": "IPSS 총점 {total}점, {severity}, 배뇨 하위점수 {v}점, 저장 하위점수 {s}점입니다.",
        "summary_qol": "삶의 질 점수는 {qol}점입니다.",
        "summary_oabss": "OABSS 총점 {total}점, {severity}입니다.",
        "summary_iief5": "IIEF-5 총점 {total}점, {severity}입니다.",
        "iief5_inactive": "성생활이 없어 점수를 산출할 수 없습니다.",
        "missing_items": "답하지 않은 문항은 {names}입니다.",
        "reask_number": "{lo}부터 {hi}까지 숫자로 다시 말씀해 주세요.",
        "restart": "알겠습니다. 가장 불편한 증상을 다시 말씀해 주시겠어요?",
        "summary_confirm_reask": "예 또는 아니오로 답해 주세요. 이 내용으로 요약지를 만들까요?",
        "infection_info": "물을 충분히 마시고, 증상이 있다면 진료를 미루지 마세요. 열이 나거나 통증이 심해지면 바로 응급실로 가야 합니다.",
        "hematuria_info": "혈뇨는 통증이 없거나 저절로 멈춰도 종양을 포함한 원인 확인이 필요합니다. 빠른 시일 안에 비뇨의학과 진료를 받으세요.",
        "scrotal_info": "고환 통증은 오늘 안에 진찰을 받아야 합니다. 갑자기 시작했거나 심하면 지금 응급실로 가세요.",
        "other_category_info": "증상을 정리했습니다. 진료 안내가 필요합니다.",
        "switch_to_ko": "한국어로 바꾸겠습니다. ",
        "switch_to_en": "I'll switch to English. ",
        "summary_outro": "이 요약은 진료 전 정리 자료이며 진단을 대체하지 않습니다. 이 내용으로 요약지를 만들까요? 예 또는 아니오로 답해 주세요.",
        "stone_info_prefix": "결석 크기와 위치는 검사로 확인해야 하며, 크기에 따라 선택이 달라집니다.",
    },
}


def _oabss_text(idx: int, text: str) -> str:
    """Do not read a spoken frequency ("3 times a day") as an option number."""
    if not re.search(r"times?\b|\bweek|\bday\b|번|회|주일|하루", text.lower()):
        return text
    m = re.search(r"\d+", text)
    if idx == 0 and m:   # daytime count -> option
        n = int(m.group(0))
        return str(0 if n <= 7 else 1 if n <= 14 else 2)
    if idx == 1 and m:   # night count -> option
        return str(min(int(m.group(0)), 3))
    return ""            # items 3-4: re-ask for the option number


# Complaint-time affirmation: _flag_affirmed was written for answers to a
# specific red-flag question, where the question supplies the context
# ("sudden" for torsion). A free-text complaint must supply that context
# itself: plain testicular pain ("my testicle hurts") goes to the scrotal
# category and the targeted battery asks the suddenness question — only
# SUDDEN testicular pain is a torsion emergency at complaint time.
def _complaint_affirms(flag_id: str, affirmed_text: str, raw_text: str) -> bool:
    if flag_id == "testicular_pain":
        sudden = any(k in raw_text.lower()
                     for k in ("sudden", "갑자기"))
        return sudden and _flag_affirmed(flag_id, affirmed_text)
    return _flag_affirmed(flag_id, affirmed_text)


class TriageSession:
    def __init__(self, lang="en"):
        self.lang = lang
        self.state = State.START
        self.summary = None
        self.emergency = False
        self.emergency_reply = ""
        self.transcript = []
        self.risk_factors = set()
        self.has_fever = False
        self._risk_step = 0              # risk questions ANSWERED so far
        self._risk_reasked = False
        self._risk_clarified = False
        self.red_flag_idx = 0            # red-flag question being asked
        self._redflag_reasked = False
        self._complaint_pending = False  # REDFLAG: complaint not yet taken
        self._redflag_list = None        # flag indices to ask (None: all 8)
        self._redflag_pos = 0            # position within _redflag_list
        self._pending_symptoms = None    # complaint symptoms, routed after battery
        self._febrile_reasked = False
        self.ipss_answers = [None] * 7
        self.ipss_idx = 0                # IPSS answers recorded so far
        self.ipss_qol = None
        self.oabss_answers = [None] * 4
        self.oabss_idx = 0
        self.iief5_answers = [None] * 5
        self.iief5_idx = 0
        self.is_sexually_active = None
        self.main_symptom = ""
        self.category = "other"
        self.scale_results = []
        self._needs_oabss = False
        self._classify_reasked = False
        self._reasked = False            # scale re-ask flag (one re-ask max)
        self._consent_reasks = 0     # consent re-asks used (two max)
        self.llm_client = llm.LLMClient()

    # ---------- plumbing ----------
    def _s(self, key: str) -> str:
        return STRINGS[self.lang][key]

    def _log_interaction(self, role: str, text: str):
        # Never record an empty AI turn: _handle_end/_handle_emergency
        # return "" and the empty string used to be stored as a phantom
        # AI turn ("") in the transcript (real calls CA0b5dca... and
        # CA8b40d5... both show it after the goodbye).
        if role == "ai" and not (text or "").strip():
            return
        self.transcript.append({"role": role, "text": text})

    def check_deterioration(self, text: str) -> bool:
        """True if the text signals sudden worsening. Caller re-screens."""
        t = llm.affirmed_clauses(text)
        return any(k in t for k in DETERIORATION_KEYWORDS)

    def _emergency_reply(self, flag_id: str) -> str:
        reasons = EMERGENCY_REASONS_EN if self.lang == "en" else EMERGENCY_REASONS
        reply = (self._s("emergency_prefix") + reasons[flag_id]
                 + self._s("emergency_suffix"))
        self.emergency_reply = reply
        return reply

    def _redflag_ids(self):
        if self._redflag_list is None:
            return list(range(len(RED_FLAGS)))
        return list(self._redflag_list)

    def _enter_redflag(self, complaint_pending=True):
        """Enter REDFLAG screening. Fresh entry asks the chief complaint
        first; deterioration re-entry (complaint_pending=False) goes
        straight to the full battery."""
        self.state = State.REDFLAG
        self.red_flag_idx = 0
        self._redflag_reasked = False
        self._complaint_pending = complaint_pending
        self._redflag_list = None
        self._redflag_pos = 0
        self._pending_symptoms = None

    def _current_question(self) -> str:
        """The prompt for the current state/index, in the current
        language. Used when the user switches language mid-flow so the
        same question is re-asked without losing position."""
        if self.state == State.START:
            return self._s("greeting")
        if self.state == State.RISKS:
            return self._s("risk_q1") if self._risk_step == 0 else self._s("risk_q2")
        if self.state == State.REDFLAG:
            if self._complaint_pending:
                return self._s("classify_prompt")
            ids = self._redflag_ids()
            if self._redflag_pos < len(ids):
                return (self._s("red_flag_qs")[ids[self._redflag_pos]]
                        + self._s("red_flag_q_suffix"))
            return self._s("classify_prompt")
        if self.state == State.CLASSIFY:
            return self._s("classify_prompt")
        if self.state == State.FEBRILE_CHECK:
            return self._s("febrile_check")
        if self.state == State.SCALE_IPSS:
            if self.ipss_idx < len(IPSS_ITEMS):
                return self._s("ipss_qs")[self.ipss_idx]
            return self._s("qol_q")
        if self.state == State.SCALE_OABSS:
            if self.oabss_idx < len(OABSS_QUESTIONS):
                return self._s("oabss_qs")[self.oabss_idx]
            return self._s("classify_prompt")
        if self.state == State.SCALE_IIEF5:
            if self.is_sexually_active is None:
                return self._s("iief5_gate")
            if self.iief5_idx < len(IIEF5_QUESTIONS):
                return self._s("iief5_qs")[self.iief5_idx]
            return self._s("classify_prompt")
        if self.state == State.SUMMARY:
            return self._summary_text()
        if self.state == State.EMERGENCY:
            return self.emergency_reply
        return ""

    def start(self) -> str:
        self.state = State.START
        prompt = self._s("greeting")
        self._log_interaction("ai", prompt)
        return prompt

    def expects_yes_no(self) -> bool:
        if self.state in (State.START, State.RISKS, State.REDFLAG,
                          State.FEBRILE_CHECK, State.SUMMARY):
            return True
        return self.state == State.SCALE_IIEF5 and self.is_sexually_active is None

    def handle_dtmf(self, digit: str) -> str:
        """1/2 mean yes/no only on yes/no questions."""
        if self.expects_yes_no() and digit in ("1", "2"):
            words = {"en": ("yes", "no"), "ko": ("네", "아니오")}[self.lang]
            return self.handle(words[int(digit) - 1])
        return self.handle(digit)

    def handle(self, text: str) -> str:
        self._log_interaction("user", text)
        # Language switch comes first: it must never be consumed as an
        # answer to the current question, and it preserves all state.
        target = llm.detect_language_switch(text)
        if target is not None and target != self.lang:
            self.lang = target
            ack = self._s("switch_to_ko") if target == "ko" else self._s("switch_to_en")
            reply = ack + self._current_question()
            self._log_interaction("ai", reply)
            return reply
        # Deterioration re-entry: every state except the ones where the
        # utterance itself is the answer being screened (REDFLAG,
        # FEBRILE_CHECK) or where no screening applies (START / EMERGENCY / END).
        if self.state not in (State.START, State.REDFLAG, State.FEBRILE_CHECK,
                              State.EMERGENCY, State.END):
            # Hematuria as the chief complaint was already screened for
            # clots, so let CLASSIFY handle it.
            probe = text
            if self.state == State.CLASSIFY:
                probe = re.sub(r"혈뇨|피가|blood in urine|bleeding", "", text,
                               flags=re.IGNORECASE)
            if self.check_deterioration(probe):
                self._enter_redflag(complaint_pending=False)
                reply = (self._s("deterioration_reentry") + self._ask_redflag())
                self._log_interaction("ai", reply)
                return reply
        handler = getattr(self, f"_handle_{self.state.name.lower()}")
        reply = handler(text)
        self._log_interaction("ai", reply)
        return reply

    # ---------- START ----------
    def _handle_start(self, text: str) -> str:
        # Only an EXPLICIT refusal ends the call here. Real call
        # CA0b5dca7a4188f723e29d93b1acb015bc (2026-12-10) ended after 25s
        # because the caller answered the consent question with "Hello?"
        # and the LLM verdict for it was "no". The LLM verdict is
        # therefore never trusted for ending the call: a rule-based
        # refusal ("no", "아니오", ...) ends it, a rule-based or LLM
        # "yes" proceeds, and anything ambiguous is re-asked TWICE
        # (short) — a confused caller who keeps saying "Hello?" is
        # only ended politely with clinic guidance on the THIRD
        # ambiguous reply (real call CA8b40d57f0c210bb1d62decd556cd0890
        # was cut off after two "Hello?"s under the old one-re-ask
        # rule, while the caller heard no reply at all).
        rule = llm.parse_yes_no(text)
        if rule is True:
            self.state = State.RISKS
            self._risk_step = 0
            return self._s("risk_q1")
        if rule is False:
            self.state = State.END
            return self._s("decline")
        parsed = self.llm_client.query(text, "긍정/부정 답변")
        if parsed.get("yes_no") is True:
            self.state = State.RISKS
            self._risk_step = 0
            return self._s("risk_q1")
        if self._consent_reasks < 2:
            self._consent_reasks += 1
            return self._s("consent_reask")
        self.state = State.END
        return self._s("decline")

    # ---------- RISKS ----------
    def _handle_risks(self, text: str) -> str:
        if self._risk_step == 0:
            return self._handle_risk_q1(text)
        return self._handle_risk_q2(text)

    def _handle_risk_q1(self, text: str) -> str:
        yes_no = self.llm_client.query(text, "긍정/부정 답변").get("yes_no")
        found = _parse_risk_factors(text)
        if yes_no is False:
            # An explicit "no" always wins, even if a factor word appears
            # in the sentence ("아니오, 당뇨는 없어요").
            self.risk_factors = set()
            self._risk_step = 1
            return self._s("risk_q2")
        if found:
            # A descriptive answer naming a factor counts as yes
            # ("당뇨가 있어요"), mirroring _flag_affirmed.
            self.risk_factors = found
            self._risk_step = 1
            return self._s("risk_q2")
        if yes_no is True:
            if not self._risk_clarified:
                # "Yes" but no factor identified: ask once which ones.
                self._risk_clarified = True
                return self._s("risk_clarify")
            # Still unidentified: a "yes" to the Q1 list means at least
            # one factor applies, so treat conservatively as high-risk
            # for the fever rule (never assume "no risk").
            self.risk_factors = {"unspecified"}
            self._risk_step = 1
            return self._s("risk_q2")
        # Ambiguous: re-ask once, then treat as no and continue.
        if not self._risk_reasked:
            self._risk_reasked = True
            return self._s("risk_q1")
        self._risk_reasked = False
        self.risk_factors = set()
        self._risk_step = 1
        return self._s("risk_q2")

    def _handle_risk_q2(self, text: str) -> str:
        yes_no = self.llm_client.query(text, "긍정/부정 답변").get("yes_no")
        if yes_no is None and any(k in text.lower() for k in _FEVER_WORDS):
            # Descriptive answer ("열이 나요" / "I have a fever") counts
            # as yes; a negated one ("열이 없어요") counts as no.
            yes_no = _fever_affirmed(text)
        if yes_no is None:
            if not self._risk_reasked:
                self._risk_reasked = True
                return self._s("risk_q2")
            self._risk_reasked = False
            self.has_fever = False
            self._enter_redflag()
            return self._ask_redflag()
        self._risk_reasked = False
        if yes_no is True:
            # Fever alone is an emergency for high-risk patients
            # (engine.screen_red_flags high-risk rule).
            if (self.risk_factors & HIGH_RISK) or "unspecified" in self.risk_factors:
                self.emergency = True
                self.state = State.EMERGENCY
                return self._emergency_reply("high_risk_fever")
            self.has_fever = True
        else:
            self.has_fever = False
        self._enter_redflag()
        return self._ask_redflag()

    # ---------- REDFLAG (chief complaint first, then targeted flags) ----------
    def _ask_redflag(self) -> str:
        if self._complaint_pending:
            return self._s("classify_prompt")
        ids = self._redflag_ids()
        if self._redflag_pos < len(ids):
            self.red_flag_idx = ids[self._redflag_pos]
            return (self._s("red_flag_qs")[self.red_flag_idx]
                    + self._s("red_flag_q_suffix"))
        # Battery done: a targeted battery routes on the stored complaint;
        # a full battery (vague complaint / deterioration) asks for the
        # complaint again, as before.
        if self._pending_symptoms is not None:
            return self._route_after_screening(self._pending_symptoms)
        self.state = State.CLASSIFY
        return self._s("classify_prompt")

    def _evaluate_complaint(self, text: str):
        """Classify a chief-complaint utterance. Returns (action, payload):
          ("emergency", flag_id) — a red flag is affirmed, or an urgent
              combination (fever + flank pain) is present.
          ("febrile", symptoms) — febrile UTI: needs the escalation
              question (FEBRILE_CHECK) before any guidance tier.
          ("route", symptoms) — no emergency; proceed to screening/scales.
          ("none", set()) — no symptoms found at all.
        """
        aff = llm.affirmed_clauses(text)
        for flag_id, _ in RED_FLAGS:
            if _complaint_affirms(flag_id, aff, text):
                return ("emergency", flag_id)
        # A symptom phrase that itself contains a negator word ("소변이 안
        # 나와요", "can't urinate") is dropped by affirmed_clauses, so an
        # affirmative-led description ("네, 소변이 전혀 안 나와요") is
        # checked against the raw text — unless the caller is denying
        # ("아니오 ..."), which parse_yes_no reports as False.
        if llm.parse_yes_no(text) is not False:
            for flag_id, _ in RED_FLAGS:
                if _complaint_affirms(flag_id, text.lower(), text):
                    return ("emergency", flag_id)
        symptoms = llm.extract_symptoms(self.llm_client, text)
        flag = urgent_flag(symptoms, self.has_fever)
        if flag == "flank_fever":
            return ("emergency", flag)
        if flag == "febrile_uti":
            return ("febrile", symptoms)
        if "anuria" in symptoms:
            return ("emergency", "anuria")
        if symptoms:
            return ("route", symptoms)
        return ("none", set())

    def _handle_complaint(self, text: str) -> str:
        """The chief complaint, asked first inside REDFLAG state."""
        self.main_symptom = text
        action, payload = self._evaluate_complaint(text)
        if action == "emergency":
            self.emergency = True
            self.state = State.EMERGENCY
            return self._emergency_reply(payload)
        if action == "febrile":
            self.category = classify(payload)
            self._febrile_reasked = False
            self.state = State.FEBRILE_CHECK
            return self._s("febrile_check")
        if action == "route":
            symptoms = payload
            self.category = classify(symptoms)
            self._pending_symptoms = symptoms
            self._complaint_pending = False
            self._redflag_list = _targeted_flag_indices(symptoms)
            self._redflag_pos = 0
            self._redflag_reasked = False
            return self._ask_redflag()
        # No symptoms found.
        if llm.is_pure_no(text):
            # A bare "no" to the complaint prompt denies having a symptom
            # to report; the first (most urgent) screen, anuria, is
            # recorded as denied and screening continues at the second
            # red flag. (The same "no" used to answer the anuria question
            # in the old fixed battery, so the turn count is unchanged.)
            self._complaint_pending = False
            self._pending_symptoms = None
            self._redflag_list = None
            self._redflag_pos = 1
            self.red_flag_idx = 1
            self._redflag_reasked = False
            return self._ask_redflag()
        # Unclear / descriptive-but-unmatched: full battery from Q1.
        self._complaint_pending = False
        self._pending_symptoms = None
        self._redflag_list = None
        self._redflag_pos = 0
        self.red_flag_idx = 0
        self._redflag_reasked = False
        return self._ask_redflag()

    def _redflag_answer(self, flag_id: str, text: str):
        """True / False / None. A described symptom beats a "no" word."""
        if _flag_affirmed(flag_id, llm.affirmed_clauses(text)):
            return True
        if llm.is_unsure(text):
            return None
        if llm.is_pure_no(text):
            return False
        yes_no = self.llm_client.query(text, "긍정/부정 답변").get("yes_no")
        # A "no" buried in a longer sentence is not trusted.
        return True if yes_no is True else None

    def _handle_redflag(self, text: str) -> str:
        if self._complaint_pending:
            return self._handle_complaint(text)
        flag_id = RED_FLAGS[self.red_flag_idx][0]
        answer = self._redflag_answer(flag_id, text)
        if answer is None and not self._redflag_reasked:
            self._redflag_reasked = True
            return (self._s("red_flag_qs")[self.red_flag_idx]
                    + self._s("red_flag_q_suffix"))
        if answer is not False:  # yes, or still unclear: safe side
            self.emergency = True
            self.state = State.EMERGENCY
            return self._emergency_reply(flag_id)
        self._redflag_reasked = False
        self._redflag_pos += 1
        return self._ask_redflag()

    # ---------- FEBRILE_CHECK (tiered guidance for febrile UTI) ----------
    def _handle_febrile_check(self, text: str) -> str:
        """One escalation question: febrile urinary symptoms WITHOUT added
        red flags get same-day-visit guidance; any added red flag (shaking
        chills, dizziness, vomiting, severe flank pain, inability to
        urinate, confusion) escalates to the 911 path. Unclear twice also
        escalates (safe side, as in _handle_redflag)."""
        yes_no = None
        if not llm.is_unsure(text):
            # "I don't know" reads as "no" to the rule parser ("don't"),
            # so unsure is checked first — as in _redflag_answer.
            yes_no = self.llm_client.query(text, "긍정/부정 답변").get("yes_no")
        if yes_no is None:
            esc = ("chills", "rigor", "dizz", "vomit", "throwing up",
                   "severe", "cannot urinate", "can't urinate", "confus",
                   "오한", "어지", "구토", "토했", "소변이 안", "의식")
            if any(k in text.lower() for k in esc):
                yes_no = True
        if yes_no is None:
            if not self._febrile_reasked:
                self._febrile_reasked = True
                return self._s("febrile_check_reask")
            yes_no = True
        self._febrile_reasked = False
        if yes_no is True:
            self.emergency = True
            self.state = State.EMERGENCY
            return self._emergency_reply("febrile_uti")
        self._build_summary()
        self.state = State.SUMMARY
        return self._s("same_day_guidance") + "\n" + self._summary_text()

    # ---------- CLASSIFY (reached after a full battery) ----------
    def _handle_classify(self, text: str) -> str:
        self.main_symptom = text
        action, payload = self._evaluate_complaint(text)
        if action == "emergency":
            self.emergency = True
            self.state = State.EMERGENCY
            return self._emergency_reply(payload)
        if action == "febrile":
            self.category = classify(payload)
            self._febrile_reasked = False
            self.state = State.FEBRILE_CHECK
            return self._s("febrile_check")
        if action == "route":
            return self._route_after_screening(payload)
        if not self._classify_reasked:
            self._classify_reasked = True
            return self._s("restart")
        return self._route_after_screening(set())

    def _route_after_screening(self, symptoms: set) -> str:
        """Category -> scales or info + summary. Shared by the targeted
        battery completion and the post-battery CLASSIFY handler.

        The graph is the single source of truth for routing; the
        deterministic code is the fallback if the graph is unavailable.
        """
        self._route_symptoms = set(symptoms)
        try:
            store = get_runtime_store()
            self.category = store.classify_symptoms(symptoms)
            self.scales = store.scales_for(self.category, symptoms)
            self.route_explanation = store.explain_route(
                symptoms, self.category, self.scales)
        except Exception:
            self.category = classify(symptoms)
            self.scales = recommended_scales(self.category, symptoms)
            self.route_explanation = []
        if self.category == "voiding":
            self._needs_oabss = "OABSS" in self.scales
            self.state = State.SCALE_IPSS
            self.ipss_idx = 0
            self.ipss_questions = self._scale_items("IPSS")
            return self.ipss_questions[0][f'text_{self.lang}']
        if self.category == "erectile":
            self.state = State.SCALE_IIEF5
            self.iief5_idx = 0
            return self._s("iief5_gate")
        if self.category == "stone":
            self.state = State.SUMMARY
            info = self._stone_info_text()
            self._build_summary()
            return info + "\n" + self._summary_text()
        if self.category == "infection":
            self.state = State.SUMMARY
            info = self._s("infection_info")
            self._build_summary()
            return info + "\n" + self._summary_text()
        self.state = State.SUMMARY
        self._build_summary()
        return (self._s({"hematuria": "hematuria_info",
                         "scrotal": "scrotal_info"}.get(
                             self.category, "other_category_info")) + "\n"
                + self._summary_text())

    # ---------- scale helpers ----------
    def _record_number(self, text: str, lo: int, hi: int):
        """Parse a scale answer. Returns (value, reask_reply_or_None).

        Unparseable input is re-asked once; on the second failure the
        item is recorded as None (never guessed).
        """
        value = self.llm_client.parse_number(text, lo, hi)
        if value is not None:
            self._reasked = False
            return value, None
        if not self._reasked:
            self._reasked = True
            return None, self._s("reask_number").format(lo=lo, hi=hi)
        self._reasked = False
        return None, None  # recorded as unanswered

    def _scale_items(self, scale: str) -> list:
        """Scale items from the graph, falling back to the in-code
        constants if the graph is unavailable."""
        try:
            store = get_runtime_store()
            return store.scale_items(scale)
        except Exception:
            pass
        return self._scale_items_fallback(scale)

    def _scale_items_fallback(self, scale: str) -> list:
        if scale == "IPSS":
            return [{"idx": i, "name": IPSS_ITEMS[i], "name_en": "",
                     "text_ko": IPSS_QUESTIONS[i],
                     "text_en": STRINGS["en"]["ipss_qs"][i],
                     "min": 0, "max": 5} for i in range(7)]
        if scale == "OABSS":
            return [{"idx": i, "name": "", "name_en": "",
                     "text_ko": OABSS_QUESTIONS[i][0],
                     "text_en": STRINGS["en"]["oabss_qs"][i],
                     "min": 0, "max": OABSS_QUESTIONS[i][1]}
                    for i in range(4)]
        if scale == "IIEF-5":
            return [{"idx": i, "name": "", "name_en": "",
                     "text_ko": IIEF5_QUESTIONS[i],
                     "text_en": STRINGS["en"]["iief5_qs"][i],
                     "min": 1, "max": 5} for i in range(5)]
        return []

    # ---------- SCALE_IPSS ----------
    def _handle_scale_ipss(self, text: str) -> str:
        if not hasattr(self, "ipss_questions"):
            self.ipss_questions = self._scale_items("IPSS")
        if self.ipss_idx < len(self.ipss_questions):
            q_data = self.ipss_questions[self.ipss_idx]
            value, reask = self._record_number(text, q_data['min'], q_data['max'])
            if reask is not None:
                return reask + " " + q_data[f'text_{self.lang}']
            self.ipss_answers[self.ipss_idx] = value
            self.ipss_idx += 1
            if self.ipss_idx < len(self.ipss_questions):
                return self.ipss_questions[self.ipss_idx][f'text_{self.lang}']
            return self._s("qol_q")
        # QoL answer pending (ipss_idx == 7)
        value, reask = self._record_number(text, 0, 6)
        if reask is not None:
            return reask + " " + self._s("qol_q")
        self.ipss_qol = value
        self.ipss_idx += 1
        result = score_ipss(self.ipss_answers, qol=self.ipss_qol)
        self.scale_results.append(result)
        if self._needs_oabss:
            self.state = State.SCALE_OABSS
            self.oabss_idx = 0
            return self._s("oabss_qs")[0]
        self.state = State.SUMMARY
        self._build_summary()
        return self._summary_text()

    # ---------- SCALE_OABSS ----------
    def _handle_scale_oabss(self, text: str) -> str:
        if not hasattr(self, "oabss_questions"):
            self.oabss_questions = self._scale_items("OABSS")
        if self.oabss_idx < len(self.oabss_questions):
            q_data = self.oabss_questions[self.oabss_idx]
            value, reask = self._record_number(
                _oabss_text(self.oabss_idx, text),
                q_data['min'], q_data['max'])
            if reask is not None:
                return reask + " " + q_data[f'text_{self.lang}']
            self.oabss_answers[self.oabss_idx] = value
            self.oabss_idx += 1
            if self.oabss_idx < len(self.oabss_questions):
                return self.oabss_questions[self.oabss_idx][f'text_{self.lang}']
            result = score_oabss(self.oabss_answers)
            self.scale_results.append(result)
        self.state = State.SUMMARY
        self._build_summary()
        return self._summary_text()

    # ---------- SCALE_IIEF5 ----------
    def _handle_scale_iief5(self, text: str) -> str:
        if self.is_sexually_active is None:
            yes_no = self.llm_client.query(text, "긍정/부정 답변").get("yes_no")
            if yes_no is None:
                return self._s("iief5_gate")
            self.is_sexually_active = bool(yes_no)
            if not self.is_sexually_active:
                result = score_iief5([], sexually_active=False)
                self.scale_results.append(result)
                self.state = State.SUMMARY
                self._build_summary()
                return self._summary_text()
            return self._s("iief5_qs")[0]
        if not hasattr(self, "iief5_questions"):
            self.iief5_questions = self._scale_items("IIEF-5")
        if self.iief5_idx < len(self.iief5_questions):
            q_data = self.iief5_questions[self.iief5_idx]
            value, reask = self._record_number(text, q_data['min'], q_data['max'])
            if reask is not None:
                return reask + " " + q_data[f'text_{self.lang}']
            self.iief5_answers[self.iief5_idx] = value
            self.iief5_idx += 1
            if self.iief5_idx < len(self.iief5_questions):
                return self.iief5_questions[self.iief5_idx][f'text_{self.lang}']
            result = score_iief5(self.iief5_answers, sexually_active=True)
            self.scale_results.append(result)
        self.state = State.SUMMARY
        self._build_summary()
        return self._summary_text()

    # ---------- STONE / INFECTION info ----------
    def _stone_info_text(self) -> str:
        options = STONE_OPTIONS_EN if self.lang == "en" else STONE_OPTIONS
        info = self._s("stone_info_prefix")
        for option in options:
            if self.lang == "en":
                info += (f" {option['name']}: {option['fits']}. "
                         f"Pros: {option['pros']}. Cons: {option['cons']}.")
            else:
                info += (f" {option['name']}: {option['fits']}. "
                         f"장점은 {option['pros']}, 단점은 {option['cons']}입니다.")
        return info

    def _handle_stone_info(self, text: str) -> str:
        # Stone info is delivered in one turn from CLASSIFY; reaching here
        # means the caller is still talking, so move to the summary.
        self.state = State.SUMMARY
        self._build_summary()
        return self._summary_text()

    def _handle_infection_info(self, text: str) -> str:
        self.state = State.SUMMARY
        self._build_summary()
        return self._summary_text()

    # ---------- SUMMARY ----------
    def _build_summary(self):
        history = {"main_symptom": self.main_symptom,
                   "red_flags": "없음" if self.lang == "ko" else "none",
                   "language": self.lang,
                   "risk_factors": sorted(self.risk_factors),
                   "fever": self.has_fever}
        self.summary = build_summary(self.category, self.scale_results, history)
        self._record_session_to_graph()

    def _record_session_to_graph(self):
        """Record this session in the RUNTIME graph store (never the
        committed public store). Best-effort: any failure is swallowed
        so triage never breaks on graph I/O. No phone number is stored
        — the id is a fresh UUID."""
        try:
            store = get_runtime_store()
            scale_answers = []
            for scale, attr in (("IPSS", "ipss_answers"),
                                ("OABSS", "oabss_answers"),
                                ("IIEF-5", "iief5_answers")):
                answers = getattr(self, attr, None)
                if answers and any(a is not None for a in answers):
                    scale_answers.append((scale, list(answers)))
            store.record_session(
                session_id=uuid.uuid4().hex, lang=self.lang,
                symptoms=getattr(self, "_route_symptoms", set()),
                category=getattr(self, "category", None),
                fired_flags=[], action="scale_summary",
                scale_answers=scale_answers)
        except Exception:
            pass

    def _severity(self, severity_ko: str) -> str:
        if self.lang == "en":
            return SEVERITY_EN.get(severity_ko, severity_ko)
        return severity_ko

    def _missing_names(self, scale: str, missing) -> str:
        if scale == "IPSS":
            if self.lang == "en":
                names = [IPSS_ITEM_NAMES_EN[IPSS_ITEMS.index(m)] for m in missing]
            else:
                names = list(missing)
            return ", ".join(names)
        if self.lang == "en":
            return ", ".join(f"item {int(m) + 1}" for m in missing)
        return ", ".join(f"{int(m) + 1}번 문항" for m in missing)

    def _summary_text(self) -> str:
        s = STRINGS[self.lang]
        category = s["summary_categories"][self.category]
        parts = [s["summary_intro"].format(category=category)]

        if hasattr(self, 'route_explanation') and self.route_explanation:
            parts.append(self._s("route_explanation_intro"))
            parts.extend(self.route_explanation)

        for r in self.scale_results:
            if r.get("scale") == "IPSS":
                parts.append(
                    s["summary_ipss"].format(
                        total=r["total"], severity=self._severity(r["severity"]),
                        v=r["voiding_subscore"], s=r["storage_subscore"]))
                if r.get("qol") is not None:
                    parts.append(s["summary_qol"].format(qol=r["qol"]))
            elif r.get("scale") == "OABSS":
                parts.append(
                    s["summary_oabss"].format(
                        total=r["total"], severity=self._severity(r["severity"])))
            elif r.get("scale") == "IIEF-5":
                if r.get("valid"):
                    parts.append(
                        s["summary_iief5"].format(
                            total=r["total"], severity=self._severity(r["severity"])))
                else:
                    parts.append(r.get("note", "") if self.lang == "ko"
                                 else s["iief5_inactive"])
            missing = r.get("missing_items") or []
            if missing:
                names = self._missing_names(r.get("scale"), missing)
                parts.append(s["missing_items"].format(names=names))
        parts.append(s["summary_outro"])
        return " ".join(parts)

    def _handle_summary(self, text: str) -> str:
        parsed = self.llm_client.query(text, "긍정/부정 답변")
        if parsed.get("yes_no") is True:
            self.state = State.END
            return ""
        if parsed.get("yes_no") is False:
            # Restart classification with a clean slate (old scale
            # results must not leak into the new summary).
            self.scale_results = []
            self.ipss_answers = [None] * 7
            self.ipss_idx = 0
            self.ipss_qol = None
            self.oabss_answers = [None] * 4
            self.oabss_idx = 0
            self.iief5_answers = [None] * 5
            self.iief5_idx = 0
            self.is_sexually_active = None
            self._needs_oabss = False
            self.state = State.CLASSIFY
            return self._s("restart")
        return self._s("summary_confirm_reask")

    # ---------- EMERGENCY / END ----------
    def _handle_emergency(self, text: str) -> str:
        self.state = State.END
        return ""

    def _handle_end(self, text: str) -> str:
        return ""
