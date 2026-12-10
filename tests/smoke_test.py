"""Live smoke test for the UroTriage relay server (port 8766).

Scenario A: emergency (anuria) — setup, consent, risks no/no,
  classify "cannot urinate" (deterioration re-entry), Q1 yes.
Scenario B: full IPSS in English — consent, risks no/no, voiding
  symptom, 2x targeted red-flag "no", 7 answers + QoL, then
  confirm summary.
Scenario C: full IPSS in Korean — "switch to Korean" first, then the
  Korean flow. Prints every exchanged token and asserts the key
  expectations. Run while the server is up.
"""
import asyncio
import json
import sys

import websockets

URL = "ws://127.0.0.1:8766/relay"


async def run_scenario(name, turns):
    print(f"=== {name} ===")
    async with websockets.connect(URL) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": f"smoke-{name}"}))
        first = json.loads(await ws.recv())
        print("setup ->", first["type"], repr(first["token"][:80]))
        assert first["type"] == "text" and first["token"]
        last_tokens = []
        for text in turns:
            await ws.send(json.dumps({"type": "prompt", "voicePrompt": text}))
            # Collect tokens until last=true
            reply = ""
            while True:
                msg = json.loads(await ws.recv())
                assert msg["type"] == "text", msg
                reply += msg["token"]
                if msg.get("last"):
                    break
            print(f"  user: {text!r}\n  ai:   {reply[:200]!r}")
            last_tokens.append(reply)
        await ws.send(json.dumps({"type": "disconnect"}))
        return last_tokens


async def main():
    a = await run_scenario("emergency-anuria",
                           ["yes", "no", "no", "yes, I cannot urinate at all",
                            "yes, I cannot urinate at all"])
    assert "911" in a[-1], a[-1]

    b = await run_scenario("ipss-full", [
        "yes",
        "no", "no",  # risk factors, fever
        "weak stream and waking up at night",
        "no", "no",  # targeted red flags: anuria, uncontrolled pain
        "3", "2", "1", "4", "3", "2", "2", "4",
    ])
    summary = b[-1]
    assert "17" in summary, summary
    assert "moderate" in summary, summary
    assert "voiding subscore 9" in summary, summary
    assert "storage subscore 8" in summary, summary

    c = await run_scenario("ipss-full-ko", [
        "switch to Korean",
        "네",
        "아니오", "아니오",  # risk factors, fever
        "소변 줄기가 약하고 밤에 자주 깨요",
        "아니오", "아니오",  # targeted red flags: anuria, uncontrolled pain
        "3", "2", "1", "4", "3", "2", "2", "4",
    ])
    summary_ko = c[-1]
    assert "17점" in summary_ko, summary_ko
    assert "중등증" in summary_ko, summary_ko
    assert "배뇨 하위점수 9점" in summary_ko, summary_ko
    assert "저장 하위점수 8점" in summary_ko, summary_ko

    # Confirm the summary: the server sends NO text token for an empty
    # reply any more (the old empty token showed up as a phantom AI
    # turn "" on the real call), then closes the WebSocket ~2s after
    # the session reaches END, which ends the call cleanly.
    print("=== ipss-confirm ===")
    async with websockets.connect(URL) as ws:
        await ws.send(json.dumps({"type": "setup", "callSid": "smoke-confirm"}))
        await ws.recv()
        for text in ["yes", "no", "no",
                     "weak stream and waking up at night",
                     "no", "no",
                     "3", "2", "1", "4", "3", "2", "2", "4"]:
            await ws.send(json.dumps({"type": "prompt", "voicePrompt": text}))
            while True:
                msg = json.loads(await ws.recv())
                if msg.get("last"):
                    break
        await ws.send(json.dumps({"type": "prompt", "voicePrompt": "yes, that's right"}))
        closed = False
        try:
            msg = await asyncio.wait_for(ws.recv(), timeout=5)
            raise AssertionError(f"expected no message after confirm, got {msg}")
        except asyncio.TimeoutError:
            pass
        except websockets.exceptions.ConnectionClosed:
            closed = True
        if not closed:
            await asyncio.wait_for(ws.wait_closed(), timeout=15)
        print("confirm -> no empty token; server closed the call")
    print("SMOKE OK")


if __name__ == "__main__":
    asyncio.run(main())
