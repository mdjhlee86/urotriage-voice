#!/usr/bin/env python3
"""Keyless triage CLI — the judges' execution path (plan v3 §4).

Runs a triage with NO keys, NO phone and NO network, and prints the
graph traversal path: symptom input -> graph walk -> classification /
scale / rationale.

Usage (from a fresh clone, after `pip install relate-db==1.6.0`):
    python3 scripts/triage_cli.py --symptoms nocturia,urgency
    python3 scripts/triage_cli.py --symptoms flank_pain,fever
    python3 scripts/triage_cli.py --symptoms fever,dysuria --risk diabetes
    python3 scripts/triage_cli.py --symptoms erectile_difficulty --lang ko
    python3 scripts/triage_cli.py --demo            # the 3 synthetic sessions
    python3 scripts/triage_cli.py --session demo-002  # 3-hop 'why' queries

The committed store (urotriage.rl) is opened READ-ONLY and holds the
ontology + synthetic demo sessions only. Nothing is recorded and no
phone number is ever asked for. This is an educational triage demo,
not a diagnosis.
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

DEFAULT_STORE = os.path.join(REPO_ROOT, "urotriage.rl")

SYMPTOM_NAMES = {
    "nocturia", "frequency", "urgency", "weak_stream", "residual",
    "intermittency", "straining", "dysuria", "hematuria", "flank_pain",
    "stone_history", "erectile_difficulty", "testicular_pain", "fever",
    "anuria",
}


def _parse_symptoms(raw):
    symptoms = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in symptoms if s not in SYMPTOM_NAMES]
    if unknown:
        raise SystemExit(
            f"unknown symptom(s): {', '.join(unknown)}\n"
            f"known: {', '.join(sorted(SYMPTOM_NAMES))}")
    return symptoms


def triage(store, symptoms, risks, lang):
    """Print the graph walk for one symptom set. Returns 0."""
    print("UroTriage Voice — keyless graph triage (no keys, no phone)")
    print(f"[1] input symptoms: {', '.join(symptoms)}")
    if risks:
        print(f"    risk factors: {', '.join(risks)}")

    # -- red-flag check: candidates, then REQUIRES evaluation ---------
    candidates = set()
    for sym in symptoms:
        candidates.update(store.red_flags_for_symptom(sym))
    print("[2] red-flag candidates "
          f"(Symptom -HAS_REDFLAG-> RedFlag): "
          f"{', '.join(sorted(candidates)) or 'none'}")
    fired = store.fired_red_flags(symptoms, risks)
    for flag in sorted(candidates):
        info = store.red_flag_info(flag)
        req = info["requires"]
        req_txt = " + ".join(req) if req else "(battery question only)"
        status = "FIRES" if flag in fired else "does not fire"
        print(f"    - {flag}: REQUIRES {req_txt} -> {status}")
    if fired:
        print("[3] EMERGENCY — a red flag fired:")
        for flag in fired:
            info = store.red_flag_info(flag)
            action = info["action"]
            reason = info["reason_en" if lang == "en" else "reason_ko"]
            print(f"    {', '.join(symptoms)} -> {flag} "
                  f"-ESCALATES_TO-> {action}")
            print(f"    reason: {reason}")
        print("    action: call 911 (or 119) right away, or go to the "
              "emergency room.")
        print("    (This demo does not place calls. If this is a real "
              "emergency, call now.)")
        return 0

    # -- classification through the graph -----------------------------
    category = store.classify_symptoms(symptoms)
    print(f"[3] classification: {', '.join(symptoms)} "
          f"-INDICATES-> {category}")
    scales = store.scales_for(category, symptoms)
    if scales:
        print(f"[4] scales: {category} -MEASURED_BY-> {', '.join(scales)}")
        for scale in scales:
            items = store.scale_items(scale)
            print(f"    {scale} ({len(items)} items):")
            for item in items:
                text = item[f"text_{lang}"]
                print(f"      [{item['idx']}] {item['name_en']} "
                      f"({item['min']}..{item['max']}): {text}")
    else:
        print(f"[4] scales: {category} has no scale — "
              "general guidance only.")
    print("[5] rationale (from the graph):")
    for line in store.explain_route(symptoms, category, scales):
        print(f"    - {line}")
    print("Note: this is an educational triage demo, not a diagnosis. "
          "It does not replace a clinician.")
    return 0


def demo(store, lang):
    """Show the 3 synthetic sessions and their 3-hop 'why' queries."""
    print("UroTriage Voice — synthetic demo sessions "
          "(the only sessions in the committed store)")
    for session_id in ("demo-001", "demo-002", "demo-003"):
        print(f"\n== {session_id} ==")
        expl = store.session_explanation(session_id)
        if expl["why_emergency"]:
            print("  why emergency (Session -HAS_SYMPTOM-> Symptom "
                  "-HAS_REDFLAG-> RedFlag -ESCALATES_TO-> Action):")
            for row in expl["why_emergency"]:
                print(f"    {row['symptom']} -> {row['flag']} "
                      f"-> {row['action']}")
        if expl["why_scale"]:
            print("  why this scale (Session -CLASSIFIED_AS-> Group "
                  "-MEASURED_BY-> Scale -HAS_ITEM-> Item):")
            seen = set()
            for row in expl["why_scale"]:
                key = (row["grp"], row["scale"])
                if key not in seen:
                    seen.add(key)
                    print(f"    {row['grp']} -> {row['scale']} "
                          f"({len([r for r in expl['why_scale'] if r['scale'] == row['scale']])} items)")
        if expl["answers"]:
            print("  answers (Session -GAVE-> Answer -TO-> ScaleItem):")
            for row in expl["answers"]:
                print(f"    {row['scale']}[{row['idx']}] {row['item']}: "
                      f"{row['value']}")
    print("\nRe-run any of these as a live walk, e.g.:")
    print("  python3 scripts/triage_cli.py --symptoms flank_pain,fever")
    return 0


def show_session(store, session_id):
    expl = store.session_explanation(session_id)
    if not (expl["why_emergency"] or expl["why_scale"] or expl["answers"]):
        print(f"no session {session_id} in this store.")
        return 1
    print(f"session {session_id}:")
    for row in expl["why_emergency"]:
        print(f"  {row['symptom']} -> {row['flag']} -> {row['action']}")
    for row in expl["why_scale"]:
        print(f"  {row['grp']} -> {row['scale']}[{row['idx']}] {row['item']}")
    for row in expl["answers"]:
        print(f"  answer {row['scale']}[{row['idx']}] {row['item']}: "
              f"{row['value']}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Keyless UroTriage graph triage (no keys, no phone).")
    parser.add_argument("--symptoms", help="comma-separated symptom ids, "
                        "e.g. nocturia,urgency")
    parser.add_argument("--risk", default="",
                        help="comma-separated risk factors, e.g. diabetes")
    parser.add_argument("--lang", default="en", choices=["en", "ko"])
    parser.add_argument("--store", default=DEFAULT_STORE,
                        help="Relate store file (default: committed urotriage.rl)")
    parser.add_argument("--demo", action="store_true",
                        help="show the 3 synthetic sessions + 3-hop queries")
    parser.add_argument("--session",
                        help="show one recorded session's 3-hop explanation")
    args = parser.parse_args(argv)

    if not os.path.exists(args.store):
        raise SystemExit(
            f"store not found: {args.store}\n"
            "Rebuild it with: python3 scripts/seed_relate.py")

    from relate_store import get_store
    store = get_store(path=args.store, read_only=True)
    try:
        if args.demo:
            return demo(store, args.lang)
        if args.session:
            return show_session(store, args.session)
        if not args.symptoms:
            parser.error("--symptoms is required (or use --demo/--session)")
        symptoms = _parse_symptoms(args.symptoms)
        risks = [r.strip() for r in args.risk.split(",") if r.strip()]
        return triage(store, symptoms, risks, args.lang)
    finally:
        store.close()


if __name__ == "__main__":
    sys.exit(main())
