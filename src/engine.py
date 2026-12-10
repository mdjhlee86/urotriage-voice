"""UroTriage Voice — deterministic triage & scoring engine.

Safety layer: red-flag rules and scale scoring live in code.
An LLM may map free-form answers to option indices and phrase
responses, but it can never relax these rules.
"""
from dataclasses import dataclass, field

# ---------- 1. Red-flag screening ----------
RED_FLAGS = [
    ("anuria", "소변이 전혀 나오지 않는다"),
    ("flank_fever", "옆구리 통증과 함께 발열·오한이 있다"),
    ("testicular_pain", "갑작스러운 한쪽 고환 통증"),
    ("priapism", "4시간 이상 발기가 지속된다"),
    ("perineal_sepsis", "회음부·음낭의 심한 통증·부종과 발열"),
    ("clot_retention", "혈뇨와 혈괴로 소변이 막힌다"),
    ("neuro_signs", "다리 힘 빠짐·회음부 감각 저하·대변 조절 이상"),
    ("uncontrolled_pain", "조절 안 되는 통증·반복 구토"),
]
HIGH_RISK = {"diabetes", "immunocompromised", "single_kidney", "pregnant", "age75plus"}

EMERGENCY_REASONS = {
    "anuria": "급성 요폐는 방광 손상과 신장 기능 저하를 일으킬 수 있어 즉시 도뇨가 필요합니다.",
    "flank_fever": "감염이 동반된 요로 폐색은 패혈증으로 진행할 수 있어 긴급 배액이 필요합니다.",
    "testicular_pain": "고환 염전은 6시간 안에 수술해야 고환을 살릴 수 있습니다.",
    "priapism": "4시간 이상 지속된 발기는 조직 손상을 일으켜 응급 처치가 필요합니다.",
    "perineal_sepsis": "푸르니에 괴저가 의심되면 즉시 수술적 치료가 필요합니다.",
    "clot_retention": "혈괴로 막힌 요로는 세척과 원인 확인이 응급으로 필요합니다.",
    "neuro_signs": "척수 압박이 의심되어 즉시 영상 검사가 필요합니다.",
    "uncontrolled_pain": "조절되지 않는 통증과 구토는 탈수와 폐색 악화 신호일 수 있습니다.",
    "febrile_uti": "배뇨 증상과 발열이 함께 있으면 신우신염·전립선염 가능성이 있어 즉시 평가가 필요합니다.",
    "high_risk_fever": "고위험군에서 발열은 빠른 악화 신호라 응급 평가가 필요합니다.",
}

EMERGENCY_REASONS_EN = {
    "anuria": "Complete inability to urinate can cause bladder and kidney damage and requires immediate catheterization.",
    "flank_fever": "Urinary obstruction with infection can lead to sepsis and requires urgent drainage.",
    "testicular_pain": "Testicular torsion must be surgically corrected within 6 hours to save the testicle.",
    "priapism": "An erection lasting over 4 hours can cause tissue damage and requires emergency treatment.",
    "perineal_sepsis": "Fournier's gangrene is a surgical emergency if suspected.",
    "clot_retention": "A urinary tract blocked by blood clots requires emergency irrigation and investigation.",
    "neuro_signs": "Spinal cord compression is suspected, requiring immediate imaging.",
    "uncontrolled_pain": "Uncontrolled pain and vomiting can be signs of dehydration and worsening obstruction.",
    "febrile_uti": "Urinary symptoms with fever may mean a kidney or prostate infection and need prompt evaluation.",
    "high_risk_fever": "Fever in a high-risk person is a sign of rapid deterioration and requires emergency evaluation.",
}

def screen_red_flags(answers: dict, risk_factors: set | None = None) -> dict:
    """answers: {flag_id: bool}. Returns emergency verdict."""
    risk_factors = risk_factors or set()
    triggered = [fid for fid, _ in RED_FLAGS if answers.get(fid)]
    if not triggered and answers.get("fever") and (risk_factors & HIGH_RISK):
        triggered = ["high_risk_fever"]
    if triggered:
        return {"emergency": True, "flags": triggered,
                "reasons": [EMERGENCY_REASONS[f] for f in triggered]}
    return {"emergency": False, "flags": [], "reasons": []}

# ---------- 2. Classification ----------
CATEGORIES = {
    "voiding": "배뇨장애",
    "stone": "요로결석 의심",
    "infection": "요로감염 의심",
    "erectile": "발기 문제",
    "hematuria": "혈뇨 (정밀검사 필요)",
    "scrotal": "고환 통증",
    "other": "기타",
}

VOIDING = {"weak_stream", "residual", "nocturia", "frequency", "urgency",
           "intermittency", "straining"}


def urgent_flag(symptoms: set, has_fever: bool = False) -> str | None:
    """Combinations that must stop triage, using fever from any turn.

    Returns "flank_fever" / "febrile_uti" for immediate-911 cases.
    Returns "febrile_uti_tiered" when fever accompanies urinary
    symptoms but no escalation sign (shaking chills / dizziness) is
    present yet: the caller then gets one clarifying question about
    chills/dizziness before any 911 guidance is given (tiered
    febrile-UTI rule, 2026-12-10: same-day clinic visit is the
    primary guidance; 911 only with chills, dizziness, or another
    red flag). Flank pain + fever stays immediate 911 (obstructed
    infected stone / sepsis risk).
    """
    if not (has_fever or "fever" in symptoms):
        return None
    if "flank_pain" in symptoms:
        return "flank_fever"
    if symptoms & (VOIDING | {"dysuria", "hematuria"}):
        if symptoms & {"chills", "dizziness"}:
            return "febrile_uti"
        return "febrile_uti_tiered"
    return None


def classify(symptoms: set) -> str:
    if "testicular_pain" in symptoms:
        return "scrotal"
    if symptoms & {"flank_pain", "stone_history"}:
        return "stone"
    if "hematuria" in symptoms:
        return "hematuria"
    if "dysuria" in symptoms:
        return "infection"
    if symptoms & VOIDING:
        return "voiding"
    if "erectile_difficulty" in symptoms:
        return "erectile"
    return "other"

def recommended_scales(category: str, symptoms: set) -> list:
    if category == "voiding":
        scales = ["IPSS"]
        if "urgency" in symptoms:
            scales.append("OABSS")
        return scales
    if category == "erectile":
        return ["IIEF5"]
    return []

# ---------- 3. Scales (scoring in code only) ----------
IPSS_ITEMS = ["잔뇨감", "빈뇨", "간헐뇨", "절박뇨", "약한 소변줄기", "힘주기", "야간뇨"]

def score_ipss(answers: list, qol: int | None = None) -> dict:
    """answers: 7 values 0..5 or None for unanswered."""
    if len(answers) != 7:
        raise ValueError("IPSS requires 7 answers")
    missing = [i for i, a in enumerate(answers) if a is None]
    vals = [a for a in answers if a is not None]
    if any(not (0 <= a <= 5) for a in vals):
        raise ValueError("IPSS answers must be 0..5")
    total = sum(vals)
    voiding = sum(answers[i] for i in (0, 2, 4, 5) if answers[i] is not None)
    storage = sum(answers[i] for i in (1, 3, 6) if answers[i] is not None)
    severity = "경증" if total <= 7 else "중등증" if total <= 19 else "중증"
    return {"scale": "IPSS", "total": total, "max": 35, "severity": severity,
            "voiding_subscore": voiding, "storage_subscore": storage,
            "qol": qol, "missing_items": [IPSS_ITEMS[i] for i in missing],
            "complete": not missing}

OABSS_MAX = [2, 3, 5, 5]

def score_oabss(answers: list) -> dict:
    if len(answers) != 4:
        raise ValueError("OABSS requires 4 answers")
    missing = [i for i, a in enumerate(answers) if a is None]
    for i, a in enumerate(answers):
        if a is not None and not (0 <= a <= OABSS_MAX[i]):
            raise ValueError(f"OABSS item {i} must be 0..{OABSS_MAX[i]}")
    total = sum(a for a in answers if a is not None)
    urgency = answers[2] or 0
    oab = urgency >= 2 and total >= 3
    severity = "경증" if total <= 5 else "중등증" if total <= 11 else "중증"
    return {"scale": "OABSS", "total": total, "max": 15, "severity": severity,
            "oab_criteria_met": oab, "missing_items": missing, "complete": not missing}

def score_iief5(answers: list, sexually_active: bool = True) -> dict:
    if not sexually_active:
        return {"scale": "IIEF-5", "valid": False,
                "note": "성생활이 없어 점수를 산출할 수 없습니다."}
    if len(answers) != 5:
        raise ValueError("IIEF-5 requires 5 answers")
    missing = [i for i, a in enumerate(answers) if a is None]
    vals = [a for a in answers if a is not None]
    if any(not (1 <= a <= 5) for a in vals):
        raise ValueError("IIEF-5 answers must be 1..5")
    total = sum(vals)
    if total >= 22: severity = "정상"
    elif total >= 17: severity = "경증"
    elif total >= 12: severity = "경도-중등도"
    elif total >= 8: severity = "중등도"
    else: severity = "중증"
    return {"scale": "IIEF-5", "total": total, "max": 25, "min": 5,
            "severity": severity, "valid": True,
            "missing_items": missing, "complete": not missing}

# ---------- 4. Stone options (EAU-based, informational only) ----------
STONE_OPTIONS = [
    {"name": "자연 배출·약물배출요법(MET)",
     "fits": "5mm 미만, 또는 5~10mm 요관 결석",
     "pros": "비침습·저비용, 5mm 미만 자연 배출률 75~90%",
     "cons": "수 주 소요, 통증 재발 가능, 감염·폐색 시 불가"},
    {"name": "체외충격파 쇄석술(ESWL)",
     "fits": "10~20mm 신장 결석",
     "pros": "절개·내시경 없음, 외래 가능",
     "cons": "제거율 60~80%, 재시술·파편 배출 과정 필요"},
    {"name": "요관내시경 수술(URS/RIRS)",
     "fits": "요관 결석, 10~20mm 신장 결석",
     "pros": "제거율 90% 내외로 가장 확실",
     "cons": "마취·입원 가능, 스텐트 불편감"},
    {"name": "경피적 신쇄석술(PCNL)",
     "fits": "20mm 초과·녹각석",
     "pros": "제거율 최대 95%",
     "cons": "침습성 가장 큼"},
]

STONE_OPTIONS_EN = [
    {"name": "Medical Expulsive Therapy (MET)",
     "fits": "For stones under 5mm, or 5-10mm ureteral stones",
     "pros": "Non-invasive, low cost, 75-90% success for stones <5mm",
     "cons": "Can take weeks, pain may recur, not for infected/obstructed cases"},
    {"name": "Extracorporeal Shock Wave Lithotripsy (ESWL)",
     "fits": "For 10-20mm kidney stones",
     "pros": "No incision or scope, outpatient procedure",
     "cons": "60-80% success, may need re-treatment, fragments must pass"},
    {"name": "Ureteroscopy (URS/RIRS)",
     "fits": "Ureteral stones, 10-20mm kidney stones",
     "pros": "High success rate (~90%), the standard for ureteral stones",
     "cons": "Requires anesthesia, may need a stent which can be uncomfortable"},
    {"name": "Percutaneous Nephrolithotomy (PCNL)",
     "fits": "For stones over 20mm or staghorn calculi",
     "pros": "Highest success rate (up to 95%)",
     "cons": "The most invasive option"},
]
# ---------- 5. Summary ----------
def build_summary(category: str, scale_results: list, history: dict) -> dict:
    return {
        "category": CATEGORIES[category],
        "scales": scale_results,
        "history": history,
        "disclaimer": "이 요약은 진료 전 정리 자료이며 진단을 대체하지 않습니다.",
    }
