import json

import pytest
from fastapi.testclient import TestClient

from src.server import app, save_session_summary
from src.state_machine import TriageSession


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr("src.server.SESSIONS_DIR", str(tmp_path))
    monkeypatch.setattr("src.server.TOKENS_FILE", str(tmp_path / "tokens.json"))
    monkeypatch.setattr("src.server.SMS_REQUESTS_FILE",
                        str(tmp_path / "sms_requests.jsonl"))
    return TestClient(app), tmp_path


def _drive_ipss(session):
    """Drive a session through consent, risks, red flags and a full
    IPSS run ([3,2,1,4,3,2,2], QoL 4 -> total 17, moderate)."""
    session.start()
    yes = "네" if session.lang == "ko" else "yes"
    no = "아니오" if session.lang == "ko" else "no"
    symptom = ("소변 줄기가 약하고 밤에 자주 깨요" if session.lang == "ko"
               else "weak stream and waking up at night")
    session.handle(yes)   # consent
    session.handle(no)    # risk Q1
    session.handle(no)    # risk Q2 (fever)
    session.handle(symptom)  # chief complaint -> voiding -> targeted screen
    session.handle(no)    # targeted red flag: anuria
    session.handle(no)    # targeted red flag: uncontrolled pain
    for answer in ["3", "2", "1", "4", "3", "2", "2"]:
        session.handle(answer)
    session.handle("4")  # QoL
    assert session.summary is not None


def test_summary_flow(client):
    http, tmp_path = client
    session = TriageSession(lang="en")
    _drive_ipss(session)
    token = save_session_summary("test-ipss-1", session)
    assert token

    # GET /summary/{token} renders the English page.
    response = http.get(f"/summary/{token}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    content = response.text
    assert "Voiding dysfunction" in content
    assert "IPSS" in content
    assert "17" in content
    assert "moderate" in content
    assert "Print" in content
    assert "window.print()" in content

    # Unknown token -> 404.
    assert http.get("/summary/does-not-exist").status_code == 404

    # POST /summary/{token}/sms with a valid phone -> 202 pending
    # (never "sent": no Twilio number exists yet).
    response = http.post(f"/summary/{token}/sms",
                         json={"phone": "+15551234567"})
    assert response.status_code == 202
    data = response.json()
    assert data["status"] == "pending"
    assert data["reason"] == "sms_not_configured"
    assert data["summary_url"].endswith(f"/summary/{token}")

    sms_file = tmp_path / "sms_requests.jsonl"
    assert sms_file.exists()
    entry = json.loads(sms_file.read_text().splitlines()[0])
    assert entry["phone"] == "+15551234567"
    assert entry["status"] == "pending"
    assert entry["token"] == token

    # Invalid phone -> 422; unknown token -> 404.
    assert http.post(f"/summary/{token}/sms",
                     json={"phone": "010-1234"}).status_code == 422
    assert http.post("/summary/does-not-exist/sms",
                     json={"phone": "+15551234567"}).status_code == 404

    # A second session gets a different token and its own page.
    session2 = TriageSession(lang="ko")
    _drive_ipss(session2)
    token2 = save_session_summary("test-ipss-2", session2)
    assert token2 != token
    response = http.get(f"/summary/{token2}")
    assert response.status_code == 200
    content = response.text
    assert "진료 요약지" in content
    assert "중등증" in content
    assert "배뇨장애" in content
    assert "인쇄" in content


def test_summary_emergency_banner(client):
    http, _ = client
    session = TriageSession(lang="en")
    session.start()
    session.handle("yes")
    session.handle("no")  # risk Q1
    session.handle("no")  # risk Q2
    session.handle("yes, I cannot urinate at all")  # chief complaint -> re-entry
    session.handle("yes, I cannot urinate at all")  # red-flag Q1: anuria
    assert session.emergency is True
    token = save_session_summary("test-emergency-1", session)
    content = http.get(f"/summary/{token}").text
    assert "Call 911" in content
    assert "emergency room immediately" in content
