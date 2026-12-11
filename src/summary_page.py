"""UroTriage Voice — HTML summary page.

Renders one session's summary as a printable, Astryx-style neutral
page (warm paper background, ink text, single teal accent, card
layout, max-width 720px). No JavaScript framework, no new
dependencies: plain string templates, all user-derived text escaped
with html.escape. Language follows the session's recorded language.
"""
import html

LABELS = {
    "en": {
        "title": "UroTriage Voice — Visit Summary",
        "call_time": "Call Time",
        "session_id": "Session ID",
        "classification": "Classification",
        "emergency_banner": "Call 911 / go to the emergency room immediately",
        "scales": "Scales",
        "key_history": "Key History",
        "main_symptom": "Main Symptom",
        "risk_factors": "Risk Factors",
        "fever": "Fever",
        "red_flags": "Red Flags",
        "next_step": "Recommended Next Step",
        "unanswered_items": "Unanswered Items",
        "none": "None",
        "yes": "Yes",
        "no": "No",
        "footer": "This summary is for organizing information before your visit and does not replace a diagnosis.",
        "print_button": "Print",
        "oab_met": "Met",
        "oab_not_met": "Not met",
        "qol": "Quality of life",
        "voiding_storage": "Voiding / storage subscores",
        "total": "Total",
        "iief5_inactive": "There has been no sexual activity, so a score cannot be calculated.",
        "route_explanation": "How this route was chosen",
    },
    "ko": {
        "title": "UroTriage Voice — 진료 요약지",
        "call_time": "통화 시간",
        "session_id": "세션 ID",
        "classification": "분류",
        "emergency_banner": "즉시 119에 전화하거나 응급실로 가세요",
        "scales": "척도",
        "key_history": "주요 병력",
        "main_symptom": "주증상",
        "risk_factors": "위험 요인",
        "fever": "발열",
        "red_flags": "응급 신호",
        "next_step": "권장 다음 단계",
        "unanswered_items": "미응답 항목",
        "none": "없음",
        "yes": "있음",
        "no": "없음",
        "footer": "이 요약은 진료 전 정리 자료이며 진단을 대체하지 않습니다.",
        "print_button": "인쇄",
        "oab_met": "충족",
        "oab_not_met": "미충족",
        "qol": "삶의 질 점수",
        "voiding_storage": "배뇨 / 저장 하위점수",
        "total": "총점",
        "iief5_inactive": "성생활이 없어 점수를 산출할 수 없습니다.",
        "route_explanation": "이 경로가 선택된 과정",
    },
}

# engine.build_summary stores the Korean display name; map it back to
# the category key so the page can render either language.
CATEGORY_KEY_BY_KO_NAME = {
    "배뇨장애": "voiding",
    "요로결석 의심": "stone",
    "요로감염 의심": "infection",
    "발기 문제": "erectile",
    "기타": "other",
    "혈뇨 (정밀검사 필요)": "hematuria",
    "고환 통증": "scrotal",
}
CATEGORY_NAMES = {
    "en": {"voiding": "Voiding dysfunction", "stone": "Suspected urinary stone",
           "infection": "Suspected urinary infection",
           "erectile": "Erectile problem", "other": "Other",
           "hematuria": "Blood in urine (needs work-up)",
           "scrotal": "Testicular pain"},
    "ko": {"voiding": "배뇨장애", "stone": "요로결석 의심",
           "infection": "요로감염 의심", "erectile": "발기 문제", "other": "기타",
           "hematuria": "혈뇨 (정밀검사 필요)", "scrotal": "고환 통증"},
}
RECOMMENDATIONS = {
    "en": {
        "emergency": "Go to the emergency room immediately.",
        "voiding": "Bring this summary to a urology clinic visit.",
        "stone": "Urology clinic promptly; stone size and location need imaging; options were explained during the call.",
        "infection": "Clinic visit promptly; do not delay if fever or severe pain develops.",
        "erectile": "Urology / men's health clinic.",
        "hematuria": "Urology visit soon; blood in urine needs work-up even if painless.",
        "scrotal": "Examination today; emergency room if sudden or severe.",
        "other": "Clinic visit for guidance.",
    },
    "ko": {
        "emergency": "즉시 119에 전화하거나 응급실로 가세요.",
        "voiding": "이 요약지를 가지고 비뇨의학과에 방문하세요.",
        "stone": "비뇨의학과 빠른 내원; 결석 크기/위치 영상 확인 필요; 통화 중 옵션 설명됨.",
        "hematuria": "빠른 비뇨의학과 방문; 통증이 없어도 혈뇨 원인 검사 필요.",
        "scrotal": "오늘 안에 진찰; 갑작스럽거나 심하면 응급실.",
        "infection": "빠른 시일 내에 병원 방문; 발열이나 심한 통증 시 지체하지 마세요.",
        "erectile": "비뇨의학과 / 남성의원 방문.",
        "other": "안내를 위해 병원 방문.",
    },
}
SEVERITY_EN = {"경증": "mild", "중등증": "moderate", "중증": "severe",
               "정상": "normal", "경도-중등도": "mild-to-moderate",
               "중등도": "moderate"}
IPSS_ITEMS_KO = ["잔뇨감", "빈뇨", "간헐뇨", "절박뇨", "약한 소변줄기", "힘주기", "야간뇨"]
IPSS_ITEMS_EN = ["incomplete emptying", "frequency", "intermittency",
                 "urgency", "weak stream", "straining", "nocturia"]

CSS = """
body { font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; background-color: #fafaf7; color: #1a1a1a; margin: 0; padding: 1rem; }
.container { max-width: 720px; margin: auto; background: #fff; padding: 2rem; box-shadow: 0 4px 12px rgba(0,0,0,0.05); border-radius: 8px; }
header h1 { font-size: 1.5rem; color: #0f766e; margin: 0 0 0.25rem 0; }
header p { color: #555; margin: 0.25rem 0; }
.emergency { background-color: #fef2f2; border-left: 4px solid #ef4444; padding: 1rem; margin: 1rem 0; font-weight: 600; }
.section { border-top: 1px solid #e5e5e5; padding-top: 1.25rem; margin-top: 1.25rem; }
.section h3 { margin: 0 0 0.5rem 0; font-size: 1.05rem; }
.badge { display: inline-block; background: #0f766e; color: #fff; border-radius: 999px; padding: 0.2rem 0.8rem; font-size: 0.95rem; }
.scale-card { border: 1px solid #e5e5e5; border-radius: 6px; padding: 0.75rem 1rem; margin: 0.5rem 0; }
.scale-card h4 { margin: 0 0 0.25rem 0; }
.scale-card p { margin: 0.2rem 0; }
.print-button { background-color: #0f766e; color: #fff; padding: 0.6rem 1.25rem; border: none; border-radius: 4px; cursor: pointer; float: right; font-size: 1rem; }
footer { border-top: 1px solid #e5e5e5; margin-top: 1.5rem; padding-top: 1rem; color: #555; }
@media print {
  .print-button { display: none; }
  body { background: #fff; padding: 0; }
  .container { box-shadow: none; margin: 0; max-width: 100%; border: none; padding: 0; }
}
"""


def _severity(severity_ko: str, lang: str) -> str:
    if lang == "en":
        return SEVERITY_EN.get(severity_ko, severity_ko)
    return severity_ko


def _missing_names(scale_name: str, missing, lang: str) -> str:
    names = []
    for m in missing:
        if scale_name == "IPSS":
            if lang == "en" and m in IPSS_ITEMS_KO:
                names.append(IPSS_ITEMS_EN[IPSS_ITEMS_KO.index(m)])
            else:
                names.append(str(m))
        else:
            try:
                n = int(m) + 1
            except (TypeError, ValueError):
                names.append(str(m))
                continue
            names.append(f"item {n}" if lang == "en" else f"{n}번 문항")
    return ", ".join(names)


def render_summary_html(data: dict) -> str:
    """Render one saved session (see server.save_session_summary) as HTML."""
    summary = data.get("summary") or {}
    history = summary.get("history") or {}
    lang = history.get("language", "en")
    if lang not in LABELS:
        lang = "en"
    t = LABELS[lang]

    category_raw = summary.get("category", "other")
    category_key = CATEGORY_KEY_BY_KO_NAME.get(category_raw, category_raw)
    if category_key not in CATEGORY_NAMES[lang]:
        category_key = "other"
    category_name = CATEGORY_NAMES[lang][category_key]

    # Scales
    scales_html = ""
    unanswered = []
    for scale in summary.get("scales") or []:
        name = scale.get("scale")
        if name == "IPSS":
            qol = scale.get("qol")
            qol_line = (f"<p>{t['qol']}: {qol}</p>"
                        if qol is not None else "")
            scales_html += (
                '<div class="scale-card"><h4>IPSS</h4>'
                f"<p>{t['total']}: {scale.get('total', 'N/A')}/{scale.get('max', 'N/A')} "
                f"({_severity(scale.get('severity', ''), lang)})</p>"
                f"<p>{t['voiding_storage']}: {scale.get('voiding_subscore', 'N/A')} / "
                f"{scale.get('storage_subscore', 'N/A')}</p>{qol_line}</div>")
        elif name == "OABSS":
            met = t["oab_met"] if scale.get("oab_criteria_met") else t["oab_not_met"]
            scales_html += (
                '<div class="scale-card"><h4>OABSS</h4>'
                f"<p>{t['total']}: {scale.get('total', 'N/A')}/{scale.get('max', 'N/A')} "
                f"({_severity(scale.get('severity', ''), lang)})</p>"
                f"<p>OAB: {met}</p></div>")
        elif name == "IIEF-5":
            if scale.get("valid"):
                scales_html += (
                    '<div class="scale-card"><h4>IIEF-5</h4>'
                    f"<p>{t['total']}: {scale.get('total', 'N/A')}/{scale.get('max', 'N/A')} "
                    f"({_severity(scale.get('severity', ''), lang)})</p></div>")
            else:
                scales_html += (
                    '<div class="scale-card"><h4>IIEF-5</h4>'
                    f"<p>{html.escape(t['iief5_inactive'])}</p></div>")
        missing = scale.get("missing_items") or []
        if missing:
            unanswered.append(
                f"{name}: {_missing_names(name, missing, lang)}")
    if not scales_html:
        scales_html = f"<p>{t['none']}</p>"

    main_symptom = html.escape(str(history.get("main_symptom", "")) or t["none"])
    risk_factors = history.get("risk_factors") or []
    if isinstance(risk_factors, str):
        risk_factors = [risk_factors]
    risk_text = (", ".join(html.escape(str(r)) for r in risk_factors)
                 or t["none"])
    fever_text = t["yes"] if history.get("fever") else t["no"]
    red_flags = history.get("red_flags", "")
    if isinstance(red_flags, list):
        red_text = ", ".join(html.escape(str(r)) for r in red_flags) or t["none"]
    elif red_flags in ("none", "없음", "", None):
        red_text = t["none"]
    else:
        red_text = html.escape(str(red_flags))

    ended_at = data.get("ended_at") or ""
    call_time = "N/A"
    if ended_at:
        try:
            from datetime import datetime
            call_time = datetime.fromisoformat(ended_at).strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            call_time = html.escape(str(ended_at))
    session_id_short = html.escape(str(data.get("sessionId", ""))[:8])

    emergency_banner = (f'<div class="emergency">{t["emergency_banner"]}</div>'
                        if data.get("emergency") else "")
    recommendation = RECOMMENDATIONS[lang].get(
        "emergency" if data.get("emergency") else category_key,
        RECOMMENDATIONS[lang]["other"])
    unanswered_html = html.escape(", ".join(unanswered)) or t["none"]
    # engine.build_summary stores the disclaimer in Korean only; the
    # English page must not render Korean text (audit 2026-12-10: the
    # stored Korean disclaimer leaked into the English summary page).
    disclaimer = (t["footer"] if lang == "en"
                  else html.escape(str(summary.get("disclaimer")
                                       or t["footer"])))

    route_explanation = data.get("route_explanation")
    route_explanation_html = ""
    if route_explanation and isinstance(route_explanation, list):
        route_explanation_html = (
            '<div class="section">'
            f"<h3>{t['route_explanation']}</h3>"
            "<p>" + "<br>".join(html.escape(line)
                             for line in route_explanation) + "</p>"
            "</div>")

    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{t["title"]}</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">
<button class="print-button" onclick="window.print()">{t["print_button"]}</button>
<header>
<h1>{t["title"]}</h1>
<p>{t["call_time"]}: {call_time} &nbsp;|&nbsp; {t["session_id"]}: {session_id_short}</p>
</header>
{emergency_banner}
<div class="section">
<h3>{t["classification"]}</h3>
<p><span class="badge">{html.escape(category_name)}</span></p>
</div>
<div class="section">
<h3>{t["scales"]}</h3>
{scales_html}
</div>
<div class="section">
<h3>{t["key_history"]}</h3>
<p><b>{t["main_symptom"]}:</b> {main_symptom}</p>
<p><b>{t["risk_factors"]}:</b> {risk_text}</p>
<p><b>{t["fever"]}:</b> {fever_text}</p>
<p><b>{t["red_flags"]}:</b> {red_text}</p>
</div>
<div class="section">
<h3>{t["next_step"]}</h3>
<p>{html.escape(recommendation)}</p>
</div>
{route_explanation_html}
<div class="section">
<h3>{t["unanswered_items"]}</h3>
<p>{unanswered_html}</p>
</div>
<footer>
<p><small>{disclaimer}</small></p>
</footer>
</div>
</body>
</html>
"""
