"""UroTriage Voice — Conversation Relay WebSocket server (FastAPI).

Twilio Conversation Relay protocol (subset used in stage 1):
- Twilio opens ws://.../relay and sends {"type": "setup", ...}.
- Then {"type": "prompt", "voicePrompt": "<STT text>"} per user turn,
  {"type": "interrupt"} on barge-in, {"type": "dtmf", "digit": "1"}
  for keypad input, {"type": "disconnect"} at call end.
- The server answers with {"type": "text", "token": "...",
  "last": true} — "last" marks the final token of one assistant turn.

Run from src/:  python3 -m uvicorn server:app --host 0.0.0.0 --port 8766
Run from repo root: python3 src/server.py
"""
import asyncio
import os
import sys
import json
import uuid
import secrets
import re
from datetime import datetime, timezone

# Import that works both as `uvicorn server:app` from src/ and as
# `python3 src/server.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from state_machine import TriageSession, State  # noqa: E402
from llm import llm_available  # noqa: E402
from summary_page import render_summary_html #noqa: E402
from demo_page import render_demo_html # noqa: E402
from trigger_page import render_trigger_html # noqa: E402
import twilio_config # noqa: E402

import uvicorn  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse # noqa: E402

app = FastAPI()
active_sessions = {}
SESSIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sessions")
TOKENS_FILE = os.path.join(SESSIONS_DIR, "tokens.json")
SMS_REQUESTS_FILE = os.path.join(SESSIONS_DIR, "sms_requests.jsonl")
UROTRIAGE_PUBLIC_URL = os.environ.get("UROTRIAGE_PUBLIC_URL", "http://127.0.0.1:8766")
CALL_REQUESTS_FILE = os.path.join(SESSIONS_DIR, "call_requests.jsonl")

def save_session_summary(session_id: str, session: TriageSession) -> str:
    """Saves the session summary, generates a token, and updates the token index."""
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    token = secrets.token_urlsafe(16)
    summary_path = f"/summary/{token}"
    summary_url = f"{UROTRIAGE_PUBLIC_URL}{summary_path}"
    
    session_data = {
        "sessionId": session_id,
        "summary": session.summary,
        "transcript": session.transcript,
        "emergency": session.emergency,
        "summary_token": token,
        "summary_path": summary_path,
        "summary_url": summary_url,
        "ended_at": datetime.now(timezone.utc).isoformat(),
    }
    
    summary_file_path = os.path.join(SESSIONS_DIR, f"{session_id}.json")
    # Atomic write: readers (E2E close(), summary page) must never see a
    # half-written file. Write to a temp file in the same dir, then rename.
    tmp_path = summary_file_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(session_data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, summary_file_path)

    try:
        with open(TOKENS_FILE, "r+", encoding="utf-8") as f:
            tokens = json.load(f)
            tokens[token] = session_id
            f.seek(0)
            json.dump(tokens, f)
            f.truncate()
    except (FileNotFoundError, json.JSONDecodeError):
        with open(TOKENS_FILE, "w", encoding="utf-8") as f:
            json.dump({token: session_id}, f)
            
    return token


@app.get("/")
def read_root():
    return {"message": "UroTriage Voice Relay. Use /health for status and /relay for WebSocket."}


@app.get("/health")
def health_check():
    try:
        with open(TOKENS_FILE, "r", encoding="utf-8") as f:
            num_tokens = len(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError):
        num_tokens = 0
        
    return {
        "status": "ok",
        "llm": llm_available(),
        "sessions": len(active_sessions),
        "summary_pages": num_tokens,
    }


async def _send_reply(websocket: WebSocket, reply: str):
    """Split a reply into <=500-char text tokens; the last chunk of a
    turn always carries "last": true so Twilio knows the turn ended."""
    if not reply:
        await websocket.send_json({"type": "text", "token": "", "last": True})
        return
    chunks = [reply[i:i + 500] for i in range(0, len(reply), 500)]
    for i, chunk in enumerate(chunks):
        await websocket.send_json({
            "type": "text",
            "token": chunk,
            "last": i == len(chunks) - 1,
        })


@app.websocket("/relay")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    session_id = None
    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")
            if msg_type == "setup":
                session_id = (data.get("callSid") or data.get("sessionId")
                              or uuid.uuid4().hex)
                session = TriageSession()
                active_sessions[session_id] = session
                print(f"[{datetime.now()}] Session started: {session_id}", flush=True)
                first_prompt = session.start()
                await websocket.send_json(
                    {"type": "text", "token": first_prompt, "last": False})

            elif msg_type == "prompt":
                if session_id and session_id in active_sessions:
                    session = active_sessions[session_id]
                    prompt_text = data.get("voicePrompt") or data.get("text") or ""
                    reply = await asyncio.to_thread(session.handle, prompt_text)
                    await _send_reply(websocket, reply)

            elif msg_type == "interrupt":
                # Barge-in: stop current speech.
                await websocket.send_json({"type": "text", "token": "", "last": True})

            elif msg_type == "dtmf":
                if session_id and session_id in active_sessions:
                    session = active_sessions[session_id]
                    digit = str(data.get("digit", ""))
                    reply = await asyncio.to_thread(session.handle_dtmf, digit)
                    await _send_reply(websocket, reply)

            elif msg_type == "disconnect":
                break
            # Unknown message types are ignored.

    except WebSocketDisconnect:
        pass
    finally:
        if session_id and session_id in active_sessions:
            session = active_sessions.pop(session_id)
            token = save_session_summary(session_id, session)
            print(f"[{datetime.now()}] Session ended: {session_id}. "
                  f"Summary token: {token}", flush=True)
        try:
            if websocket.client_state.name == "CONNECTED":
                await websocket.close()
        except Exception:
            pass



@app.get("/summary/{token}")
async def get_summary(token: str):
    try:
        with open(TOKENS_FILE, "r", encoding="utf-8") as f:
            tokens = json.load(f)
        session_id = tokens.get(token)
        if not session_id:
            raise FileNotFoundError

        summary_file_path = os.path.join(SESSIONS_DIR, f"{session_id}.json")
        with open(summary_file_path, "r", encoding="utf-8") as f:
            summary_data = json.load(f)
        
        html_content = render_summary_html(summary_data)
        return HTMLResponse(content=html_content)
    except (FileNotFoundError, json.JSONDecodeError):
        return JSONResponse(status_code=404, content={"detail": "summary not found"})

@app.post("/summary/{token}/sms")
async def request_sms(token: str, request: dict):
    try:
        with open(TOKENS_FILE, "r", encoding="utf-8") as f:
            tokens = json.load(f)
        session_id = tokens.get(token)
        if not session_id:
            raise FileNotFoundError

        summary_file_path = os.path.join(SESSIONS_DIR, f"{session_id}.json")
        with open(summary_file_path, "r", encoding="utf-8") as f:
            summary_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return JSONResponse(status_code=404, content={"detail": "summary not found"})

    phone = request.get("phone")
    if not phone or not re.match(r"^\+[1-9]\d{7,14}$", phone):
        return JSONResponse(status_code=422, content={"detail": "phone must be E.164, e.g. +15551234567"})

    sms_request = {
        "token": token,
        "phone": phone,
        "requested_at": datetime.now(timezone.utc).isoformat(),
        "status": "pending"
    }

    os.makedirs(SESSIONS_DIR, exist_ok=True)
    with open(SMS_REQUESTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(sms_request) + "\n")

    return JSONResponse(status_code=202, content={
        "status": "pending",
        "reason": "sms_not_configured",
        "detail": "SMS sending is not configured yet — no Twilio number is provisioned.",
        "summary_url": summary_data["summary_url"]
    })

@app.get("/trigger")
def get_trigger_page():
    return HTMLResponse(render_trigger_html(
        twilio_config.calls_enabled(),
        twilio_config.TWILIO_FROM_NUMBER
    ))

@app.post("/api/call")
async def create_call(request: Request):
    data = await request.json()
    phone = data.get("phone")
    if not phone or not re.match(r"^\+[1-9]\d{7,14}$", phone):
        return JSONResponse(status_code=422, content={"detail": "Phone must be E.164, e.g. +15551234567"})

    if not twilio_config.calls_enabled():
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        with open(CALL_REQUESTS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "phone": phone,
                "requested_at": datetime.now(timezone.utc).isoformat(),
                "status": "pending"
            }) + "\n")
        return JSONResponse(status_code=202, content={
            "status": "pending",
            "reason": "number_not_purchased",
            "detail": "Outbound calls are not live yet — no Twilio number is provisioned (Twilio requires a compliance profile with government ID before a number can be purchased). Your request is recorded as pending. You can test the live agent right now in your browser: https://urotriage.nasforth.shop/demo"
        })

    async with httpx.AsyncClient() as client:
        try:
            auth = (twilio_config.TWILIO_ACCOUNT_SID, twilio_config.TWILIO_AUTH_TOKEN)
            url = f"https://api.twilio.com/2010-04-01/Accounts/{twilio_config.TWILIO_ACCOUNT_SID}/Calls.json"
            twiml_url = f"{twilio_config.UROTRIAGE_PUBLIC_URL}/twiml"
            
            response = await client.post(
                url,
                auth=auth,
                data={
                    "To": phone,
                    "From": twilio_config.TWILIO_FROM_NUMBER,
                    "Url": twiml_url,
                    "Method": "POST",
                }
            )
            
            if response.status_code == 201:
                call_sid = response.json().get("sid")
                return JSONResponse(status_code=202, content={"status": "calling", "call_sid": call_sid})
            else:
                return JSONResponse(status_code=502, content={"detail": f"Twilio API error: {response.text}"})

        except httpx.RequestError as e:
            return JSONResponse(status_code=502, content={"detail": f"Could not connect to Twilio API: {e}"})


@app.api_route("/twiml", methods=["GET", "POST"])
async def get_twiml(request: Request):
    ws_url = twilio_config.relay_ws_url()
    twiml = f'<Response><Connect><ConversationRelay url="{ws_url}"/></Connect></Response>'
    return PlainTextResponse(twiml, media_type="application/xml")


if __name__ == "__main__":
    port = int(os.environ.get("UROTRIAGE_PORT", 8766))
    uvicorn.run("server:app", host="0.0.0.0", port=port)


@app.get("/demo")
def get_demo_page():
    return HTMLResponse(render_demo_html())


@app.post("/api/chat")
async def chat_endpoint(request: Request):
    """Text-chat twin of the voice relay: drives the SAME TriageSession
    state machine over HTTP. Emergency screening and scale scoring stay
    in engine.py / state_machine.py — this endpoint only routes text."""
    data = await request.json()
    session_id = data.get("session_id")
    message = data.get("message")

    if session_id and session_id in active_sessions:
        session = active_sessions[session_id]
        # Existing session: a message is required; a blank one must not
        # advance the state machine.
        if not isinstance(message, str) or not message.strip():
            return JSONResponse(status_code=422,
                                content={"detail": "message is required"})
        reply = session.handle(message)
    else:
        # New session (absent or unknown id): greeting first, exactly
        # like the WebSocket setup flow. The message in this first
        # request is ignored.
        session_id = f"chat-{uuid.uuid4().hex}"
        session = TriageSession()
        active_sessions[session_id] = session
        reply = session.start()

    done = session.state == State.END
    token = None
    summary_url = None
    if done:
        # Same saver as the WebSocket disconnect path. Note: an emergency
        # reply leaves the session in EMERGENCY (not done); the following
        # turn moves it to END and only then is the summary saved.
        token = save_session_summary(session_id, session)
        summary_url = f"{UROTRIAGE_PUBLIC_URL}/summary/{token}"
        active_sessions.pop(session_id, None)

    return JSONResponse({
        "reply": reply,
        "state": session.state.name,
        "session_id": session_id,
        "done": done,
        "summary_token": token,
        "summary_url": summary_url,
    })
