"""Tests for the relay server's cut-off guard and no-response watchdog
(server.py). These run over a real TestClient WebSocket — no live calls.

- Cut-off guard (run 5b295a2ef9cd): a prompt arriving <CUTOFF_GUARD_S
  after a question was sent is re-asked once, not consumed.
- Watchdog (run 6528c71c25c1): no prompt within NO_RESPONSE_TIMEOUT_S
  re-asks the question once, then ends the call politely.
"""
import asyncio
import html
import re
import threading

import pytest
from fastapi.testclient import TestClient

import src.server as server
from src.server import NoResponseWatchdog, app

client = TestClient(app)


def _recv_text(ws):
    """Collect text tokens until last=true; strip the SSML wrapper."""
    parts = []
    while True:
        msg = ws.receive_json()
        assert msg["type"] == "text", msg
        parts.append(re.sub(r"<[^>]+>", "", msg["token"]))
        if msg.get("last"):
            break
    return html.unescape("".join(parts))


def _setup(ws, call_sid):
    ws.send_json({"type": "setup", "callSid": call_sid})
    return _recv_text(ws)


def _barge_in(ws):
    """Send an interrupt event (as Twilio does when the caller speaks
    over the agent) and drain its empty-token reply."""
    ws.send_json({"type": "interrupt"})
    assert _recv_text(ws) == ""


def test_cutoff_guard_reasks_once_then_consumes(monkeypatch):
    monkeypatch.setattr(server, "CUTOFF_GUARD_S", 0.5)
    with client.websocket_connect("/relay") as ws:
        _setup(ws, "guard-test-1")
        ws.send_json({"type": "prompt", "voicePrompt": "yes"})
        assert "diabetes" in _recv_text(ws)  # risk Q1
        # Barge in immediately (<0.5s after Q1 was sent): the answer
        # must trigger a re-ask, not be consumed.
        _barge_in(ws)
        ws.send_json({"type": "prompt", "voicePrompt": "no"})
        reply = _recv_text(ws)
        assert "Sorry, let me repeat the question" in reply
        assert "diabetes" in reply
        # Same answer again: now it is consumed (one re-ask per question).
        ws.send_json({"type": "prompt", "voicePrompt": "no"})
        assert "fever" in _recv_text(ws)  # risk Q2
        ws.send_json({"type": "disconnect"})


def test_cutoff_guard_ignores_fast_answer_without_interrupt(monkeypatch):
    """A fast answer with NO interrupt means the caller heard the
    question (e.g. the WS test scripts, which send turns back-to-back):
    it is consumed normally."""
    monkeypatch.setattr(server, "CUTOFF_GUARD_S", 0.5)
    with client.websocket_connect("/relay") as ws:
        _setup(ws, "guard-test-2")
        ws.send_json({"type": "prompt", "voicePrompt": "yes"})
        assert "diabetes" in _recv_text(ws)  # risk Q1
        ws.send_json({"type": "prompt", "voicePrompt": "no"})
        reply = _recv_text(ws)
        assert "repeat the question" not in reply
        assert "fever" in reply  # risk Q2
        ws.send_json({"type": "disconnect"})


def test_cutoff_guard_ignores_late_interrupt(monkeypatch):
    import time
    monkeypatch.setattr(server, "CUTOFF_GUARD_S", 0.5)
    with client.websocket_connect("/relay") as ws:
        _setup(ws, "guard-test-3")
        ws.send_json({"type": "prompt", "voicePrompt": "yes"})
        assert "diabetes" in _recv_text(ws)  # risk Q1
        time.sleep(0.7)  # interrupt lands after the guard window
        _barge_in(ws)
        ws.send_json({"type": "prompt", "voicePrompt": "no"})
        reply = _recv_text(ws)
        assert "repeat the question" not in reply
        assert "fever" in reply  # risk Q2
        ws.send_json({"type": "disconnect"})


def test_cutoff_guard_skips_greeting_consent(monkeypatch):
    """The barge-in 'Yes' at consent (0.7s after the re-ask starts) must
    still be consumed: the guard does not apply to START."""
    monkeypatch.setattr(server, "CUTOFF_GUARD_S", 0.5)
    with client.websocket_connect("/relay") as ws:
        _setup(ws, "guard-test-4")
        ws.send_json({"type": "prompt", "voicePrompt": "Hello?"})
        assert "didn't catch" in _recv_text(ws)  # consent re-ask
        ws.send_json({"type": "prompt", "voicePrompt": "Yes"})
        assert "diabetes" in _recv_text(ws)  # risk Q1, not a re-ask
        ws.send_json({"type": "disconnect"})


def test_watchdog_class_reasks_once_then_gives_up():
    calls = []

    async def _on_reask():
        calls.append("reask")

    async def _on_give_up():
        calls.append("give_up")

    async def main():
        wd = NoResponseWatchdog(0.05, lambda: True, _on_reask, _on_give_up)
        await wd.arm()
        await asyncio.sleep(0.2)
        wd.cancel()

    asyncio.run(main())
    assert calls == ["reask", "give_up"]


def test_watchdog_cancel_resets_reask_budget():
    calls = []

    async def _on_reask():
        calls.append("reask")

    async def _on_give_up():
        calls.append("give_up")

    async def main():
        wd = NoResponseWatchdog(0.05, lambda: True, _on_reask, _on_give_up)
        await wd.arm()
        await asyncio.sleep(0.07)  # first window fires -> re-ask
        assert calls == ["reask"]
        wd.cancel()  # a prompt arrived: budget resets
        await wd.arm()
        await asyncio.sleep(0.07)  # re-ask again, not give-up
        assert calls == ["reask", "reask"]
        wd.cancel()

    asyncio.run(main())


def test_estimate_speech_seconds_covers_summary():
    """The spoken summary (~52 words) must estimate longer than the
    22 s watchdog window, so the watchdog can no longer fire
    mid-summary; a short question must estimate well under it."""
    summary = ("Let me summarize. Your category is Voiding dysfunction. "
               "IPSS total 4, mild, voiding subscore 2, storage subscore 2. "
               "Quality of life score is 1. This summary is for organizing "
               "information before your visit and does not replace a "
               "diagnosis. Shall I make a summary sheet from this? "
               "Please answer yes or no.")
    assert server._estimate_speech_seconds(summary) > server.NO_RESPONSE_TIMEOUT_S
    assert server._estimate_speech_seconds(
        "Are you unable to pass urine at all?") < 5.0


def test_watchdog_grace_delays_window():
    """arm(utterance_s=...) delays the window by the speech time: the
    timer measures silence AFTER the agent stops speaking."""
    calls = []

    async def _on_reask():
        calls.append("reask")

    async def _on_give_up():
        calls.append("give_up")

    async def main():
        wd = NoResponseWatchdog(0.05, lambda: True, _on_reask, _on_give_up)
        await wd.arm(utterance_s=0.3)  # window is 0.05 + 0.3 = 0.35 s
        await asyncio.sleep(0.15)
        assert calls == []  # grace not yet elapsed
        await asyncio.sleep(0.3)
        assert calls == ["reask"]  # fired at ~0.35 s
        await asyncio.sleep(0.45)  # second window keeps the grace
        assert calls == ["reask", "give_up"]
        wd.cancel()

    asyncio.run(main())


def test_watchdog_reasks_then_ends_politely_over_ws(monkeypatch):
    """No prompt at all: the greeting is re-asked once, then the call
    ends with clinic guidance. Receives run in a thread so a missing
    message fails the test instead of hanging it."""
    monkeypatch.setattr(server, "NO_RESPONSE_TIMEOUT_S", 0.25)
    # The greeting's speech estimate (~13 s) would swamp the 0.25 s
    # timeout under test: stub the estimator so this test still
    # exercises the re-ask/give-up sequence, not the grace.
    monkeypatch.setattr(server, "_estimate_speech_seconds",
                        lambda text: 0.0)
    messages = []
    errors = []

    def run():
        try:
            with client.websocket_connect("/relay") as ws:
                messages.append(_setup(ws, "watchdog-test-1"))
                messages.append(_recv_text(ws))  # watchdog re-ask
                messages.append(_recv_text(ws))  # watchdog give-up
                ws.send_json({"type": "disconnect"})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout=20)
    assert not t.is_alive(), "watchdog WS test hung"
    assert not errors, errors
    assert "AI assistant" in messages[0]
    assert "didn't hear your answer" in messages[1]
    assert "cannot hear you" in messages[2]
    assert "clinic" in messages[2]
