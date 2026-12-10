"""Live E2E test for the UroTriage relay server (port 8766).

Runs 10 E2E scenarios (E1-E10) + 5 LLM natural-language variant
scenarios (V1-V5) against the live WebSocket, then measures per-turn
round-trip latency and checks barge-in (interrupt).

Variant scenarios are ADAPTIVE: an ambiguous first answer may either be
mapped by the LLM or trigger one re-ask. The driver inspects the reply
and sends the fallback number only when a re-ask actually happened, so
the turn count can never desync (a fixed turn list would swallow the
QoL answer after a re-ask and leave the summary null).

Exit 0 + "E2E OK (10/10)" / "LLM-VARIANT OK (5/5)" only if every
assertion passes. Latency is written to tests/e2e_latency.json
(absolute path, no CWD dependence). Pure stdlib (no numpy).
"""
import asyncio
import json
import sys
import time
from pathlib import Path

import websockets

URL = "ws://127.0.0.1:8766/relay"
BASE = Path(__file__).resolve().parent
SESSIONS_DIR = BASE.parent / "src" / "sessions"
LATENCY_FILE = BASE / "e2e_latency.json"

REASK = "Please answer again"
P = ["yes", "no", "no"]  # consent, risk Q1 no, risk Q2 no -> CLASSIFY


def assert_in(sub, full, msg):
    assert sub in full, f"{msg}: expected {sub!r} in reply {full[:200]!r}"


def assert_equal(expected, actual, msg):
    assert expected == actual, f"{msg}: expected {expected!r}, got {actual!r}"


def percentile(values, pct):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    k = (len(ordered) - 1) * pct / 100.0
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


class LiveSession:
    """One live WS conversation. send() returns the AI reply, records RTT."""

    def __init__(self, name):
        self.name = name
        self.ws = None
        self.replies = []
        self.rtts = []

    async def __aenter__(self):
        self.ws = await websockets.connect(URL)
        await self.ws.send(json.dumps({"type": "setup", "callSid": self.name}))
        greeting = json.loads(await self.ws.recv())
        assert greeting["type"] == "text" and greeting["token"], "empty greeting"
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def send(self, text):
        start = time.time()
        await self.ws.send(json.dumps({"type": "prompt", "voicePrompt": text}))
        reply = ""
        while True:
            msg = json.loads(await self.ws.recv())
            assert msg["type"] == "text", msg
            reply += msg["token"]
            if msg.get("last"):
                break
        rtt = time.time() - start
        self.rtts.append(rtt)
        self.replies.append(reply)
        print(f"  user: {text!r}\n  ai:   {reply[:110]!r} ({rtt:.2f}s)")
        return reply

    async def close(self):
        await self.ws.send(json.dumps({"type": "disconnect"}))
        await self.ws.close()
        session_file = SESSIONS_DIR / f"{self.name}.json"
        for _ in range(20):
            if session_file.exists():
                break
            await asyncio.sleep(0.25)
        with open(session_file, "r", encoding="utf-8") as f:
            return json.load(f)


async def run_fixed(name, turns):
    print(f"--- Running scenario: {name} ---")
    async with LiveSession(name) as sess:
        for turn in turns:
            await sess.send(turn)
        data = await sess.close()
    return sess.replies, data, sess.rtts


async def run_ipss_variant(name, first, fallback, expected_total):
    """IPSS flow where the Q1 answer is ambiguous.

    Returns (reasked, rtts). Q1 ends up as fallback's value when a re-ask
    happens, or as the LLM-mapped value otherwise; either way the total
    must equal expected_total.
    """
    print(f"--- Running scenario: {name} ---")
    async with LiveSession(name) as sess:
        for turn in P + ["weak stream and waking up at night", "no", "no"]:
            await sess.send(turn)
        r1 = await sess.send(first)
        reasked = REASK in r1
        print(f"  [{name}] first answer re-asked: {reasked}")
        if reasked:
            await sess.send(fallback)
        for turn in ["2", "1", "4", "3", "2", "2", "4"]:  # Q2-Q7 + QoL
            await sess.send(turn)
        data = await sess.close()
    total = data["summary"]["scales"][0]["total"]
    assert_equal(expected_total, total, name)
    return reasked, sess.rtts


async def run_dont_know(name):
    """V3: 'I don't know' twice -> item recorded as unanswered."""
    print(f"--- Running scenario: {name} ---")
    async with LiveSession(name) as sess:
        for turn in P + ["weak stream and waking up at night", "no", "no"]:
            await sess.send(turn)
        r1 = await sess.send("I don't know")
        assert_in(REASK, r1, name + " first dont-know must re-ask")
        r2 = await sess.send("I don't know")
        assert REASK not in r2, f"{name}: second dont-know must move on, got {r2[:120]!r}"
        for turn in ["2", "1", "4", "3", "2", "2", "4"]:  # Q2-Q7 + QoL
            await sess.send(turn)
        data = await sess.close()
    scale = data["summary"]["scales"][0]
    assert_equal(14, scale["total"], name)
    assert_equal(False, scale["complete"], name)
    assert_equal(["잔뇨감"], scale["missing_items"], name)
    return sess.rtts


async def main():
    all_rtts = []
    failures = []
    notes = {}

    scenarios = {
        "E1": (["yes", "no", "no", "yes, I cannot urinate at all",
                "yes, I cannot urinate at all"],
               lambda r, s: (assert_in("911", r[-1], "E1"),
                             assert_equal(True, s["emergency"], "E1"))),
        "E2": (["yes", "no", "no", "my testicle hurts",
                "sudden pain in one testicle"],
               lambda r, s: (assert_in("911", r[-1], "E2"),
                             assert_in("6 hours", r[-1], "E2"),
                             assert_equal(True, s["emergency"], "E2"))),
        "E3": (["yes", "no", "no", "I have side pain and fever"],
               lambda r, s: (assert_in("911", r[-1], "E3"),
                             assert_in("sepsis", r[-1], "E3"),
                             assert_equal(True, s["emergency"], "E3"))),
        "E4": (P + ["weak stream and waking up at night",
                    "no", "no",  # targeted: anuria, uncontrolled pain
                    "3", "2", "1", "4", "3", "2", "2", "4"],
               lambda r, s: (assert_in("17", r[-1], "E4"),
                             assert_in("moderate", r[-1], "E4"),
                             assert_equal(17, s["summary"]["scales"][0]["total"], "E4"))),
        "E5": (P + ["weak stream",
                    "no", "no",
                    "1", "0", "1", "0", "1", "0", "1", "2"],
               lambda r, s: (assert_in("mild", r[-1], "E5"),
                             assert_equal(4, s["summary"]["scales"][0]["total"], "E5"),
                             assert_equal(3, s["summary"]["scales"][0]["voiding_subscore"], "E5"),
                             assert_equal(1, s["summary"]["scales"][0]["storage_subscore"], "E5"))),
        "E6": (P + ["I can't hold my urine, I have to rush to the toilet, and I wake up at night",
                    "no", "no",
                    "2", "2", "1", "3", "2", "1", "2", "3",
                    "1", "2", "3", "1"],
               lambda r, s: (assert_in("OABSS", r[-1], "E6"),
                             assert_in("moderate", r[-1], "E6"),
                             assert_equal(7, s["summary"]["scales"][1]["total"], "E6"),
                             assert_equal(True, s["summary"]["scales"][1]["oab_criteria_met"], "E6"))),
        "E7": (P + ["difficulty with erections",
                    "no",  # targeted: priapism
                    "yes",
                    "4", "4", "4", "4", "4"],
               lambda r, s: (assert_in("IIEF-5", r[-1], "E7"),
                             assert_in("20", r[-1], "E7"),
                             assert_in("mild", r[-1], "E7"),
                             assert_equal(20, s["summary"]["scales"][0]["total"], "E7"))),
        "E8": (P + ["flank pain and hematuria"] + ["no"] * 8,  # multi-group: full screen
               lambda r, s: (assert_in("ESWL", r[-1], "E8"),
                             assert_in("PCNL", r[-1], "E8"),
                             assert_in("Suspected urinary stone", r[-1], "E8"),
                             assert_equal("요로결석 의심", s["summary"]["category"], "E8"))),
        "E9": (P + ["I had a kidney stone before, now I have side pain again",
                    "no", "no", "no"],  # targeted: flank_fever, anuria, pain
               lambda r, s: (assert_in("URS", r[-1], "E9"),
                             assert_in("MET", r[-1], "E9"),
                             assert_equal("요로결석 의심", s["summary"]["category"], "E9"))),
        "E10": (P + ["burning pain when urinating",
                     "no", "no"],  # targeted: flank_fever, uncontrolled pain
                lambda r, s: (assert_in("water", r[-1], "E10"),
                              assert_equal("요로감염 의심", s["summary"]["category"], "E10"))),
    }

    for name, (turns, validate) in scenarios.items():
        try:
            replies, session, rtts = await run_fixed(name, turns)
            all_rtts.extend({"scenario": name, "turn": i, "rtt_s": r}
                            for i, r in enumerate(rtts))
            validate(replies, session)
        except Exception as e:
            failures.append((name, e))

    if not failures:
        print("\nE2E OK (10/10)")

    # --- LLM variants (adaptive) ---
    try:
        reasked, rtts = await run_ipss_variant("V1", "거의 매일 그래요", "5", 19)
        notes["V1"] = f"re-asked={reasked}, Q1=5, total 19"
        all_rtts.extend({"scenario": "V1", "turn": i, "rtt_s": r}
                        for i, r in enumerate(rtts))
    except Exception as e:
        failures.append(("V1", e))
    try:
        reasked, rtts = await run_ipss_variant("V2", "sometimes", "2", 16)
        notes["V2"] = f"re-asked={reasked}, Q1=2, total 16"
        all_rtts.extend({"scenario": "V2", "turn": i, "rtt_s": r}
                        for i, r in enumerate(rtts))
    except Exception as e:
        failures.append(("V2", e))
    try:
        rtts = await run_dont_know("V3")
        notes["V3"] = "re-asked once, then unanswered (missing 잔뇨감, total 14)"
        all_rtts.extend({"scenario": "V3", "turn": i, "rtt_s": r}
                        for i, r in enumerate(rtts))
    except Exception as e:
        failures.append(("V3", e))
    try:
        # V4: an ambiguous chief complaint ("maybe") is re-asked, then a
        # clear complaint continues to the targeted screen and IPSS 17.
        turns = (["yes", "no", "no", "maybe",
                  "weak stream and waking up at night",
                  "no", "no",  # targeted: anuria, uncontrolled pain
                  "3", "2", "1", "4", "3", "2", "2", "4"])
        replies, session, rtts = await run_fixed("V4", turns)
        all_rtts.extend({"scenario": "V4", "turn": i, "rtt_s": r}
                        for i, r in enumerate(rtts))
        assert_in("most bothersome symptom", replies[3], "V4 re-ask")
        assert_equal(17, session["summary"]["scales"][0]["total"], "V4")
        notes["V4"] = "'maybe' re-asked at classify, then total 17"
    except Exception as e:
        failures.append(("V4", e))
    try:
        turns = (P + ["weak stream and waking up at night", "no", "no",
                      "seven", "3", "2", "1", "4", "3", "2", "2", "4"])
        replies, session, rtts = await run_fixed("V5", turns)
        all_rtts.extend({"scenario": "V5", "turn": i, "rtt_s": r}
                        for i, r in enumerate(rtts))
        assert_in(REASK, replies[6], "V5 re-ask")
        assert_equal(17, session["summary"]["scales"][0]["total"], "V5")
        notes["V5"] = "'seven' re-asked (out of range), then 3 recorded, total 17"
    except Exception as e:
        failures.append(("V5", e))

    variant_failed = [n for n, _ in failures if n.startswith("V")]
    if not variant_failed:
        print("LLM-VARIANT OK (5/5)")
    for name, note in notes.items():
        print(f"  {name}: {note}")

    # --- Latency ---
    rtt_values = [t["rtt_s"] for t in all_rtts]
    if rtt_values:
        latency_data = {
            "turns": all_rtts,
            "mean_s": sum(rtt_values) / len(rtt_values),
            "max_s": max(rtt_values),
            "p95_s": percentile(rtt_values, 95),
        }
        with open(LATENCY_FILE, "w", encoding="utf-8") as f:
            json.dump(latency_data, f, indent=2)
        print(f"\nLatency stats written to {LATENCY_FILE}")
        print(f"  Mean: {latency_data['mean_s']:.2f}s, "
              f"Max: {latency_data['max_s']:.2f}s, "
              f"p95: {latency_data['p95_s']:.2f}s "
              f"({len(rtt_values)} turns)")

    # --- Interrupt (barge-in) ---
    try:
        async with websockets.connect(URL) as ws:
            await ws.send(json.dumps({"type": "setup", "callSid": "interrupt-test"}))
            await ws.recv()  # greeting
            await ws.send(json.dumps({"type": "interrupt"}))
            msg = json.loads(await ws.recv())
            assert msg["token"] == "" and msg["last"] is True, msg
            await ws.send(json.dumps({"type": "disconnect"}))
        print("Interrupt check OK")
    except Exception as e:
        failures.append(("interrupt", e))

    if failures:
        print("\n--- FAILURES ---")
        for name, error in failures:
            print(f"{name}: {error}")
        sys.exit(1)
    print("\nALL E2E CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
