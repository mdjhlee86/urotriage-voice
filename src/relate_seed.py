"""UroTriage Voice — Relate graph seed data (plan v3).

The graph is the single source of truth for non-emergency routing, scale
lookup and session explanation. Emergency screening itself stays in the
deterministic code (engine.py); the graph mirrors the code's decision
data so parity tests can compare the two.

Model (v3 — Treatment and GuidelineSource REMOVED; they are not part of
the phone-triage path and conflict with the "no diagnosis / no
prescription" rule):

  Symptom -HAS_REDFLAG-> RedFlag      candidate link (mirrors
                                        state_machine._targeted_flag_indices)
  RedFlag -REQUIRES-> Symptom         ALL must be present for the flag to
                                        fire from symptoms alone
  RedFlag.requires_any (list)         at least one must be present
  RedFlag.requires_any_risk (list)    at least one risk factor must apply
  Symptom -INDICATES-> DiseaseGroup   with a priority (engine.classify
                                        order: scrotal 1, stone 2,
                                        hematuria 3, infection 4,
                                        voiding 5, erectile 6)
  DiseaseGroup -MEASURED_BY-> Scale   ord + optional requires_symptom
                                        (OABSS needs urgency)
  Scale -HAS_ITEM-> ScaleItem         verbatim question texts, ko + en
  RedFlag -ESCALATES_TO-> Action      call_911 / same_day_visit /
                                        scale_summary
  Session -HAS_SYMPTOM-> Symptom
  Session -CLASSIFIED_AS-> DiseaseGroup
  Session -GAVE-> Answer -TO-> ScaleItem   (v2's ScaleItem -ANSWERED->
                                        Answer was wrong: ScaleItem nodes
                                        are shared across sessions, so it
                                        could not tell whose answer it was)
  Session -TRIGGERED-> RedFlag
  Session -RESULTED_IN-> Action

Only the four symptom-inferable flags carry REQUIRES edges: anuria,
flank_fever, febrile_uti, high_risk_fever. The other six battery flags
fire only on a direct yes answer to their question (the code asks them;
a bare symptom is not enough — e.g. testicular pain alone is not
torsion without suddenness, hematuria alone is not clot retention).
Their REQUIRES set is empty, so fired_red_flags() never returns them
from symptoms alone.

Public store rule: the committed .rl holds the ontology + SYNTHETIC
sessions only (demo-001/002/003). Runtime sessions go to the gitignored
copy (see relate_store.get_runtime_store). No phone numbers are stored
anywhere.
"""

import os

# ---------------------------------------------------------------- data ---

SYMPTOMS = [
    ("nocturia", "야간뇨", "Nocturia"),
    ("frequency", "빈뇨", "Urinary frequency"),
    ("urgency", "절박뇨", "Urgency"),
    ("weak_stream", "약한 소변줄기", "Weak urinary stream"),
    ("residual", "잔뇨감", "Incomplete bladder emptying"),
    ("intermittency", "간헐뇨", "Intermittency"),
    ("straining", "힘주기", "Straining to begin urination"),
    ("dysuria", "배뇨통", "Painful urination"),
    ("hematuria", "혈뇨", "Blood in urine"),
    ("flank_pain", "옆구리 통증", "Flank pain"),
    ("stone_history", "결석 병력", "History of urinary stones"),
    ("erectile_difficulty", "발기 문제", "Erectile difficulty"),
    ("testicular_pain", "고환 통증", "Testicular pain"),
    ("fever", "발열", "Fever"),
    ("anuria", "무뇨", "Inability to pass urine"),
]

# (name, ord, ko_label, ko_reason, en_reason, kind,
#  requires, requires_any, requires_any_risk, action)
# ko_label = RED_FLAGS question text; ko/en reasons = EMERGENCY_REASONS.
RED_FLAGS = [
    ("anuria", 0, "소변이 전혀 나오지 않는다",
     "급성 요폐는 방광 손상과 신장 기능 저하를 일으킬 수 있어 즉시 도뇨가 필요합니다.",
     "Complete inability to urinate can cause bladder and kidney damage and requires immediate catheterization.",
     "battery", ["anuria"], [], [], "call_911"),
    ("flank_fever", 1, "옆구리 통증과 함께 발열·오한이 있다",
     "감염이 동반된 요로 폐색은 패혈증으로 진행할 수 있어 긴급 배액이 필요합니다.",
     "Urinary obstruction with infection can lead to sepsis and requires urgent drainage.",
     "battery", ["flank_pain", "fever"], [], [], "call_911"),
    ("testicular_pain", 2, "갑작스러운 한쪽 고환 통증",
     "고환 염전은 6시간 안에 수술해야 고환을 살릴 수 있습니다.",
     "Testicular torsion must be surgically corrected within 6 hours to save the testicle.",
     "battery", [], [], [], "call_911"),
    ("priapism", 3, "4시간 이상 발기가 지속된다",
     "4시간 이상 지속된 발기는 조직 손상을 일으켜 응급 처치가 필요합니다.",
     "An erection lasting over 4 hours can cause tissue damage and requires emergency treatment.",
     "battery", [], [], [], "call_911"),
    ("perineal_sepsis", 4, "회음부·음낭의 심한 통증·부종과 발열",
     "푸르니에 괴저가 의심되면 즉시 수술적 치료가 필요합니다.",
     "Fournier's gangrene is a surgical emergency if suspected.",
     "battery", [], [], [], "call_911"),
    ("clot_retention", 5, "혈뇨와 혈괴로 소변이 막힌다",
     "혈괴로 막힌 요로는 세척과 원인 확인이 응급으로 필요합니다.",
     "A urinary tract blocked by blood clots requires emergency irrigation and investigation.",
     "battery", [], [], [], "call_911"),
    ("neuro_signs", 6, "다리 힘 빠짐·회음부 감각 저하·대변 조절 이상",
     "척수 압박이 의심되어 즉시 영상 검사가 필요합니다.",
     "Spinal cord compression is suspected, requiring immediate imaging.",
     "battery", [], [], [], "call_911"),
    ("uncontrolled_pain", 7, "조절 안 되는 통증·반복 구토",
     "조절되지 않는 통증과 구토는 탈수와 폐색 악화 신호일 수 있습니다.",
     "Uncontrolled pain and vomiting can be signs of dehydration and worsening obstruction.",
     "battery", [], [], [], "call_911"),
    ("febrile_uti", 8, "발열을 동반한 배뇨 증상",
     "배뇨 증상과 발열이 함께 있으면 신우신염·전립선염 가능성이 있어 즉시 평가가 필요합니다.",
     "Urinary symptoms with fever may mean a kidney or prostate infection and need prompt evaluation.",
     "inferred", ["fever"],
     ["dysuria", "hematuria", "weak_stream", "residual", "nocturia",
      "frequency", "urgency", "intermittency", "straining"],
     [], "same_day_visit"),
    ("high_risk_fever", 9, "고위험군의 발열",
     "고위험군에서 발열은 빠른 악화 신호라 응급 평가가 필요합니다.",
     "Fever in a high-risk person is a sign of rapid deterioration and requires emergency evaluation.",
     "inferred", ["fever"], [],
     ["diabetes", "immunocompromised", "single_kidney", "pregnant", "age75plus"],
     "call_911"),
]

# (symptom, flag) — mirrors state_machine._targeted_flag_indices
# (COMPLAINT_FLAGS + voiding symptoms -> anuria, uncontrolled_pain).
HAS_REDFLAG = [
    ("flank_pain", "flank_fever"), ("flank_pain", "anuria"),
    ("flank_pain", "uncontrolled_pain"),
    ("stone_history", "flank_fever"), ("stone_history", "anuria"),
    ("stone_history", "uncontrolled_pain"),
    ("dysuria", "flank_fever"), ("dysuria", "anuria"),
    ("dysuria", "uncontrolled_pain"),
    ("hematuria", "clot_retention"), ("hematuria", "anuria"),
    ("hematuria", "flank_fever"),
    ("testicular_pain", "testicular_pain"),
    ("testicular_pain", "perineal_sepsis"),
    ("erectile_difficulty", "priapism"),
    ("erectile_difficulty", "perineal_sepsis"),
    ("fever", "flank_fever"), ("fever", "anuria"),
    ("fever", "uncontrolled_pain"),
]
for _s in ("weak_stream", "residual", "nocturia", "frequency", "urgency",
           "intermittency", "straining"):
    HAS_REDFLAG.append((_s, "anuria"))
    HAS_REDFLAG.append((_s, "uncontrolled_pain"))

# (name, ko, en)
DISEASE_GROUPS = [
    ("voiding", "배뇨장애", "Voiding dysfunction"),
    ("stone", "요로결석 의심", "Suspected urinary stone"),
    ("infection", "요로감염 의심", "Suspected urinary infection"),
    ("erectile", "발기 문제", "Erectile problem"),
    ("hematuria", "혈뇨 (정밀검사 필요)", "Blood in urine (needs work-up)"),
    ("scrotal", "고환 통증", "Testicular pain"),
    ("other", "기타", "Other"),
]

# (symptom, group, priority) — engine.classify order.
INDICATES = [
    ("testicular_pain", "scrotal", 1),
    ("flank_pain", "stone", 2), ("stone_history", "stone", 2),
    ("hematuria", "hematuria", 3),
    ("dysuria", "infection", 4),
    ("weak_stream", "voiding", 5), ("residual", "voiding", 5),
    ("nocturia", "voiding", 5), ("frequency", "voiding", 5),
    ("urgency", "voiding", 5), ("intermittency", "voiding", 5),
    ("straining", "voiding", 5),
    ("erectile_difficulty", "erectile", 6),
]

# (group, scale, ord, requires_symptom or None)
MEASURED_BY = [
    ("voiding", "IPSS", 0, None),
    ("voiding", "OABSS", 1, "urgency"),
    ("erectile", "IIEF-5", 0, None),
]

SCALES = [
    ("IPSS", 0, 35),
    ("OABSS", 0, 15),
    ("IIEF-5", 5, 25),
]

# (scale, idx, name_ko, name_en, text_ko, text_en, min, max)
# Texts are VERBATIM from state_machine.py (IPSS_QUESTIONS /
# OABSS_QUESTIONS / IIEF5_QUESTIONS and STRINGS en ipss_qs/oabss_qs/
# iief5_qs). Do not paraphrase.
SCALE_ITEMS = [
    ("IPSS", 0, "잔뇨감", "Incomplete emptying",
     "소변을 보고 난 후에도 소변이 남아 있는 느낌이 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
     "Over the past month, how often have you had a sensation of not emptying your bladder completely after you finished urinating? Answer with a number from 0, not at all, to 5, almost always.",
     0, 5),
    ("IPSS", 1, "빈뇨", "Frequency",
     "소변을 보고 2시간 이내에 다시 소변을 보고 싶은 느낌이 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
     "Over the past month, how often have you had to urinate again less than two hours after you finished urinating? 0 not at all to 5 almost always.",
     0, 5),
    ("IPSS", 2, "간헐뇨", "Intermittency",
     "소변을 보는 도중에 줄기가 끊겼다가 다시 이어지는 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
     "Over the past month, how often have you found you stopped and started again several times when you urinated? 0 not at all to 5 almost always.",
     0, 5),
    ("IPSS", 3, "절박뇨", "Urgency",
     "소변을 참기 어려운 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
     "Over the past month, how often have you found it difficult to postpone urination? 0 not at all to 5 almost always.",
     0, 5),
    ("IPSS", 4, "약한 소변줄기", "Weak stream",
     "소변 줄기가 약하다고 느낀 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
     "Over the past month, how often have you had a weak urinary stream? 0 not at all to 5 almost always.",
     0, 5),
    ("IPSS", 5, "힘주기", "Straining",
     "소변을 볼 때 힘을 주어야 하는 경우가 얼마나 자주 있습니까? 0 전혀 없음부터 5 거의 항상까지 숫자로 답해 주세요.",
     "Over the past month, how often have you had to push or strain to begin urination? 0 not at all to 5 almost always.",
     0, 5),
    ("IPSS", 6, "야간뇨", "Nocturia",
     "잠자는 동안 소변을 보기 위해 몇 번이나 일어납니까? 0 전혀 없음부터 5번 이상까지 숫자로 답해 주세요.",
     "Over the past month, how many times did you most typically get up to urinate from the time you went to bed at night until the time you got up in the morning? 0 none to 5 five or more times.",
     0, 5),
    ("OABSS", 0, "낮 빈뇨", "Daytime frequency",
     "낮에 소변을 몇 번 보십니까? 0은 7번 이하, 1은 8번에서 14번, 2는 15번 이상입니다.",
     "How many times do you typically urinate from waking in the morning to sleeping at night? 0 is 7 or fewer, 1 is 8 to 14, 2 is 15 or more.",
     0, 2),
    ("OABSS", 1, "밤 빈뇨", "Nighttime frequency",
     "밤에 소변 때문에 몇 번 일어나십니까? 0은 0번, 1은 1번, 2는 2번, 3은 3번 이상입니다.",
     "How many times do you typically wake up to urinate from sleeping at night to waking in the morning? 0 is none, 1 is once, 2 is twice, 3 is three or more times.",
     0, 3),
    ("OABSS", 2, "절박뇨", "Urgency",
     "갑자기 소변이 마려워 참기 힘든 적이 얼마나 자주 있습니까? 0 전혀 없음, 1 일주일에 한 번 미만, 2 일주일에 한 번 이상, 3 하루 한 번 정도, 4 하루 2에서 4번, 5 하루 5번 이상 중 번호로 답해 주세요.",
     "How often do you have a sudden desire to urinate, which is difficult to defer? 0 not at all, 1 less than once a week, 2 once a week or more, 3 about once a day, 4 two to four times a day, 5 five times a day or more. Say the option number.",
     0, 5),
    ("OABSS", 3, "절박성 요실금", "Urge incontinence",
     "참지 못하고 소변이 새는 적이 얼마나 자주 있습니까? 0 전혀 없음, 1 일주일에 한 번 미만, 2 일주일에 한 번 이상, 3 하루 한 번 정도, 4 하루 2에서 4번, 5 하루 5번 이상 중 번호로 답해 주세요.",
     "How often do you leak urine because you cannot defer the sudden desire to urinate? 0 not at all, 1 less than once a week, 2 once a week or more, 3 about once a day, 4 two to four times a day, 5 five times a day or more. Say the option number.",
     0, 5),
    ("IIEF-5", 0, "발기 자신감", "Erection confidence",
     "발기에 대한 자신감이 어느 정도입니까? 1 매우 낮음부터 5 매우 높음까지 숫자로 답해 주세요.",
     "How do you rate your confidence that you could get and keep an erection? 1 very low to 5 very high.",
     1, 5),
    ("IIEF-5", 1, "발기 경직도", "Erection firmness",
     "발기가 삽입할 수 있을 만큼 단단했던 적이 얼마나 자주 있습니까? 1 거의 전혀부터 5 거의 항상까지 숫자로 답해 주세요.",
     "When you had erections with sexual stimulation, how often were your erections hard enough for penetration? 1 almost never to 5 almost always.",
     1, 5),
    ("IIEF-5", 2, "발기 유지", "Maintaining erection",
     "성관계 중에 발기를 유지할 수 있었습니까? 1 거의 전혀부터 5 거의 항상까지 숫자로 답해 주세요.",
     "During intercourse, how often were you able to maintain your erection after you had penetrated your partner? 1 almost never to 5 almost always.",
     1, 5),
    ("IIEF-5", 3, "성관계 완수", "Completing intercourse",
     "성관계를 끝까지 마치는 것이 얼마나 어려웠습니까? 1 매우 어려움부터 5 전혀 어렵지 않음까지 숫자로 답해 주세요.",
     "During intercourse, how difficult was it to maintain your erection to completion of intercourse? 1 extremely difficult to 5 not difficult.",
     1, 5),
    ("IIEF-5", 4, "성생활 만족도", "Intercourse satisfaction",
     "성생활에 대한 만족도는 어느 정도입니까? 1 매우 불만족부터 5 매우 만족까지 숫자로 답해 주세요.",
     "When you attempted intercourse, how often was it satisfactory for you? 1 almost never to 5 almost always.",
     1, 5),
]

ACTIONS = [
    ("call_911", "119에 전화 또는 응급실 방문", "Call 911 / go to the emergency room"),
    ("same_day_visit", "당일 진료 예약", "Book a same-day visit"),
    ("scale_summary", "척도 결과 요약", "Scale summary"),
]

# Synthetic demo sessions (the ONLY sessions in the committed store).
# demo-001: voiding + urgency -> IPSS + OABSS.
# demo-002: flank pain + fever -> flank_fever emergency (the 3-hop demo).
# demo-003: erectile -> IIEF-5.
DEMO_SESSIONS = [
    {"id": "demo-001", "lang": "en",
     "symptoms": ["nocturia", "urgency", "weak_stream"],
     "category": "voiding", "fired_flags": [], "action": "scale_summary",
     "scale_answers": [("IPSS", [3, 2, 1, 2, 3, 1, 4]),
                       ("OABSS", [1, 2, 3, 1])]},
    {"id": "demo-002", "lang": "en",
     "symptoms": ["flank_pain", "fever"],
     "category": None, "fired_flags": ["flank_fever"], "action": "call_911",
     "scale_answers": []},
    {"id": "demo-003", "lang": "en",
     "symptoms": ["erectile_difficulty"],
     "category": "erectile", "fired_flags": [], "action": "scale_summary",
     "scale_answers": [("IIEF-5", [2, 2, 3, 2, 2])]},
]


# ------------------------------------------------------------- seeding ---

def seed(path):
    """(Re)build the store at *path* from the data above.

    Deletes an existing file first so re-seeding is idempotent. Returns
    (node_count, rel_count). Requires relate-db (pinned 1.6.0).
    """
    import relate

    if os.path.exists(path):
        os.remove(path)
    conn = relate.connect(path)
    try:
        _seed_conn(conn)
        row = conn.execute(
            "MATCH (n) OPTIONAL MATCH (n)-[r]->() "
            "RETURN count(DISTINCT n) AS nodes, count(r) AS rels").single()
        return row["nodes"], row["rels"]
    finally:
        conn.close()


def _seed_conn(conn):
    """Seed an already-open writable connection (also used by tests)."""
    # Nodes.
    for name, ko, en in SYMPTOMS:
        conn.execute(
            "CREATE (:Symptom {name: $n, ko: $ko, en: $en})",
            {"n": name, "ko": ko, "en": en})
    for (name, ord_, ko, reason_ko, reason_en, kind,
         req, req_any, req_risk, action) in RED_FLAGS:
        conn.execute(
            "CREATE (:RedFlag {name: $n, ord: $o, ko: $ko, "
            "reason_ko: $rk, reason_en: $re, kind: $k, "
            "requires_any: $ra, requires_any_risk: $rr, action: $a})",
            {"n": name, "o": ord_, "ko": ko, "rk": reason_ko,
             "re": reason_en, "k": kind, "ra": req_any, "rr": req_risk,
             "a": action})
    for name, ko, en in DISEASE_GROUPS:
        conn.execute(
            "CREATE (:DiseaseGroup {name: $n, ko: $ko, en: $en})",
            {"n": name, "ko": ko, "en": en})
    for name, lo, hi in SCALES:
        conn.execute(
            "CREATE (:Scale {name: $n, min: $lo, max: $hi})",
            {"n": name, "lo": lo, "hi": hi})
    for (scale, idx, name_ko, name_en, text_ko, text_en, lo, hi) in SCALE_ITEMS:
        conn.execute(
            "CREATE (:ScaleItem {scale: $s, idx: $i, name: $nk, "
            "name_en: $ne, text_ko: $tk, text_en: $te, min: $lo, max: $hi})",
            {"s": scale, "i": idx, "nk": name_ko, "ne": name_en,
             "tk": text_ko, "te": text_en, "lo": lo, "hi": hi})
    for name, ko, en in ACTIONS:
        conn.execute(
            "CREATE (:Action {name: $n, ko: $ko, en: $en})",
            {"n": name, "ko": ko, "en": en})
    # Edges.
    for sym, flag in HAS_REDFLAG:
        conn.execute(
            "MATCH (s:Symptom {name: $s}), (f:RedFlag {name: $f}) "
            "CREATE (s)-[:HAS_REDFLAG]->(f)", {"s": sym, "f": flag})
    for (name, _o, _ko, _rk, _re, _k, req, _ra, _rr, _a) in RED_FLAGS:
        for sym in req:
            conn.execute(
                "MATCH (f:RedFlag {name: $f}), (s:Symptom {name: $s}) "
                "CREATE (f)-[:REQUIRES]->(s)", {"f": name, "s": sym})
    for sym, grp, prio in INDICATES:
        conn.execute(
            "MATCH (s:Symptom {name: $s}), (g:DiseaseGroup {name: $g}) "
            "CREATE (s)-[:INDICATES {priority: $p}]->(g)",
            {"s": sym, "g": grp, "p": prio})
    for grp, scale, ord_, req_sym in MEASURED_BY:
        conn.execute(
            "MATCH (g:DiseaseGroup {name: $g}), (sc:Scale {name: $sc}) "
            "CREATE (g)-[:MEASURED_BY {ord: $o, requires_symptom: $r}]->(sc)",
            {"g": grp, "sc": scale, "o": ord_, "r": req_sym})
    for scale, idx, *_rest in SCALE_ITEMS:
        conn.execute(
            "MATCH (sc:Scale {name: $s}), "
            "(it:ScaleItem {scale: $s, idx: $i}) "
            "CREATE (sc)-[:HAS_ITEM]->(it)", {"s": scale, "i": idx})
    for (name, _o, _ko, _rk, _re, _k, _req, _ra, _rr, action) in RED_FLAGS:
        conn.execute(
            "MATCH (f:RedFlag {name: $f}), (a:Action {name: $a}) "
            "CREATE (f)-[:ESCALATES_TO]->(a)", {"f": name, "a": action})
    # Synthetic demo sessions (via the store's record path so the same
    # edges are used as in production).
    from relate_store import RelateStore
    store = RelateStore.__new__(RelateStore)
    store._conn = conn
    store._closed = False
    try:
        for demo in DEMO_SESSIONS:
            # Direct internal call: this instance has no worker thread.
            store._record_session(
                demo["id"], demo["lang"], set(demo["symptoms"]),
                demo["category"], demo["fired_flags"], demo["action"],
                demo["scale_answers"], synthetic=True)
    finally:
        store._conn = None


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "urotriage.rl"
    nodes, rels = seed(target)
    print(f"seeded {target}: {nodes} nodes, {rels} relationships")
