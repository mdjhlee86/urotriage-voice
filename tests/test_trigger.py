"""
Tests for the trigger page and /api/call endpoint.
"""
import os
import json
from fastapi.testclient import TestClient
from src.server import app, SESSIONS_DIR

client = TestClient(app)

def test_get_trigger_page():
    response = client.get("/trigger")
    assert response.status_code == 200
    assert "Call me" in response.text

def test_api_call_invalid_phone():
    response = client.post("/api/call", json={"phone": "123"})
    assert response.status_code == 422
    assert "E.164" in response.json()["detail"]

def test_api_call_pending_request():
    # Ensure calls are "disabled" by unsetting env var
    original_enabled = os.environ.get("TWILIO_CALLS_ENABLED")
    if original_enabled:
        del os.environ["TWILIO_CALLS_ENABLED"]

    requests_file = os.path.join(SESSIONS_DIR, "call_requests.jsonl")
    if os.path.exists(requests_file):
        os.remove(requests_file)

    response = client.post("/api/call", json={"phone": "+15551234567"})
    assert response.status_code == 202
    data = response.json()
    assert data["status"] == "pending"
    assert data["reason"] == "number_not_purchased"

    assert os.path.exists(requests_file)
    with open(requests_file, "r") as f:
        line = f.readline()
        assert "+15551234567" in line
    os.remove(requests_file)

    if original_enabled:
        os.environ["TWILIO_CALLS_ENABLED"] = original_enabled

def test_get_twiml():
    response = client.get("/twiml")
    assert response.status_code == 200
    assert "application/xml" in response.headers["content-type"]
    assert "ConversationRelay" in response.text
    assert "/relay" in response.text

    response_post = client.post("/twiml")
    assert response_post.status_code == 200
    assert "ConversationRelay" in response_post.text
