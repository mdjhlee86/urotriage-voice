"""
Tests for the browser text demo (POST /api/chat + GET /demo) and the
honest trigger copy. The real TriageSession state machine is driven
through HTTP — nothing is mocked.
"""
import os
import json
from fastapi.testclient import TestClient
from src.server import app, SESSIONS_DIR

client = TestClient(app)

DEMO_BANNER = ("Live text demo of the same agent that answers phone calls"
               " — try the emergency path or the IPSS path")
CALL_DETAIL = "Outbound calls are not live yet"


def _new_session():
    """POST with no session_id returns the greeting; return its id."""
    r = client.post("/api/chat", json={"message": "hello"})
    assert r.status_code == 200
    return r.json()["session_id"]


def _chat(session_id, message):
    r = client.post("/api/chat",
                    json={"session_id": session_id, "message": message})
    assert r.status_code == 200, r.text
    return r.json()


def _drive(session_id, turns):
    """Send turns in order; return the last response dict."""
    data = None
    for turn in turns:
        data = _chat(session_id, turn)
    return data


def test_get_demo_page():
    response = client.get("/demo")
    assert response.status_code == 200
    assert DEMO_BANNER in response.text
    assert "/api/chat" in response.text
    assert "Start over" in response.text
    assert "switch to Korean" in response.text
    assert "View your visit summary" in response.text


def test_chat_greeting():
    response = client.post("/api/chat", json={"message": "hello"})
    assert response.status_code == 200
    data = response.json()
    assert "Hello" in data["reply"]
    assert data["done"] is False
    assert data["state"] == "START"
    assert data["session_id"]
    assert data["summary_token"] is None
    assert data["summary_url"] is None


def test_chat_missing_message():
    session_id = _new_session()
    response = client.post("/api/chat",
                           json={"session_id": session_id, "message": "   "})
    assert response.status_code == 422
    assert "message is required" in response.json()["detail"]


def test_chat_emergency_anuria():
    session_id = _new_session()
    data = _drive(session_id,
                  ["yes", "no", "no", "yes, I cannot urinate at all",
                   "yes, I cannot urinate at all"])
    assert "911" in data["reply"]
    assert data["done"] is False
    assert data["state"] == "EMERGENCY"
    # The following turn ends the session and produces the summary.
    data = _chat(session_id, "ok")
    assert data["done"] is True
    assert data["state"] == "END"
    assert data["summary_token"]
    assert data["summary_url"]
    token = data["summary_url"].rsplit("/summary/", 1)[-1]
    summary = client.get(f"/summary/{token}")
    assert summary.status_code == 200


def test_chat_ipss_total():
    session_id = _new_session()
    turns = (["yes", "no", "no"]
             + ["weak stream and waking up at night",
                "no", "no",  # targeted red flags: anuria, uncontrolled pain
                "3", "2", "1", "4", "3", "2", "2", "4"])
    data = _drive(session_id, turns)
    assert "17" in data["reply"]
    assert "moderate" in data["reply"]
    assert data["done"] is False
    data = _chat(session_id, "yes")
    assert data["done"] is True
    assert data["summary_token"]
    token = data["summary_url"].rsplit("/summary/", 1)[-1]
    summary = client.get(f"/summary/{token}")
    assert summary.status_code == 200
    assert "17" in summary.text


def test_chat_language_switch():
    session_id = _new_session()
    _chat(session_id, "yes")
    data = _chat(session_id, "switch to Korean")
    assert "한국어로" in data["reply"]


def test_trigger_banner_honest():
    response = client.get("/trigger")
    assert response.status_code == 200
    assert CALL_DETAIL in response.text
    assert "compliance profile with government ID" in response.text
    assert "https://urotriage.nasforth.shop/demo" in response.text
    assert "stage 4" not in response.text


def test_api_call_pending_copy():
    requests_file = os.path.join(SESSIONS_DIR, "call_requests.jsonl")
    if os.path.exists(requests_file):
        os.remove(requests_file)
    response = client.post("/api/call", json={"phone": "+15551234567"})
    assert response.status_code == 202
    data = response.json()
    assert data["status"] == "pending"
    assert data["reason"] == "number_not_purchased"
    assert CALL_DETAIL in data["detail"]
    assert "compliance profile with government ID" in data["detail"]
    assert "/demo" in data["detail"]
    assert "stage 4" not in data["detail"]
    assert os.path.exists(requests_file)
    if os.path.exists(requests_file):
        os.remove(requests_file)


def test_sms_pending_copy():
    # Drive a real chat session to completion to get a genuine token;
    # never fabricate or overwrite the live token index.
    session_id = _new_session()
    turns = (["yes", "no", "no"]
             + ["weak stream and waking up at night",
                "no", "no",  # targeted red flags: anuria, uncontrolled pain
                "3", "2", "1", "4", "3", "2", "2", "4", "yes"])
    data = _drive(session_id, turns)
    assert data["done"] is True
    token = data["summary_url"].rsplit("/summary/", 1)[-1]

    sms_file = os.path.join(SESSIONS_DIR, "sms_requests.jsonl")
    before = (open(sms_file, encoding="utf-8").read()
              if os.path.exists(sms_file) else None)
    response = client.post(f"/summary/{token}/sms",
                           json={"phone": "+15551234567"})
    assert response.status_code == 202
    detail = response.json()["detail"]
    assert "SMS sending is not configured yet" in detail
    assert "no Twilio number is provisioned" in detail
    assert "stage 4" not in detail
    if before is None:
        if os.path.exists(sms_file):
            os.remove(sms_file)
    else:
        with open(sms_file, "w", encoding="utf-8") as f:
            f.write(before)
