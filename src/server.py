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
import httpx
import uuid
import secrets
import re
import time
from datetime import datetime, timezone
from xml.sax.saxutils import escape

# Import that works both as `uvicorn server:app` from src/ and as
# `python3 src/server.py` from the repo root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from state_machine import TriageSession, State  # noqa: E402
from llm import llm_available, detect_language_switch  # noqa: E402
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
        "route_explanation": getattr(session, "route_explanation", None),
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


@app.get("/session/{session_id}/transcript")
def get_session_transcript(session_id: str):
    """Live transcript of an in-progress relay session (read-only).

    The QA caller polls this after each agent turn to detect a re-ask:
    without it the driver is index-driven and a single agent re-ask
    silently shifts every later scripted answer by one (run
    cbf0d313f37f: a garbled IPSS answer triggered a re-ask, the driver
    sent the next script line as the re-ask answer, and the QoL slot
    ended up receiving the summary-confirm "Yes"). Only in-memory
    sessions are visible; ended sessions are in sessions/<id>.json.
    """
    session = active_sessions.get(session_id)
    if session is None:
        return JSONResponse(status_code=404,
                            content={"detail": "session not found"})
    return {"session_id": session_id, "state": session.state.name,
            "transcript": session.transcript}


async def _send_reply(websocket: WebSocket, reply: str, first: bool = False):
    """Split a reply into <=500-char plain-text chunks, wrap each chunk
    in SSML (85% speaking rate), and send them as text tokens; the last
    chunk of a turn always carries "last": true so Twilio knows the turn
    ended. An empty reply sends NOTHING: an empty text token used to be
    recorded as a phantom AI turn ("") after the call had effectively
    ended (real call CA0b5dca7a4188f723e29d93b1acb015bc)."""
    if not reply or not reply.strip():
        return
    chunks = [reply[i:i + 500] for i in range(0, len(reply), 500)]
    for i, chunk in enumerate(chunks):
        await websocket.send_json({
            "type": "text",
            "token": _wrap_ssml(chunk),
            "last": i == len(chunks) - 1,
            # NOTE (2026-12-10): "preemptible": True was tried here and
            # REVERTED -- two QA runs (0e5def210590, 141c56503f1b) showed
            # no change (turn-2 latency still 12.4s/13.9s, barge-in stop
            # still ~10s, window-capped). Twilio does not preempt the
            # playing utterance with the next reply in this setup, so the
            # flag is a no-op for the barge-in tail. See HANDOFF.
        })


# Conversation Relay passes SSML tags through inside text tokens
# (Twilio changelog: SSML is supported when ttsProvider is Google or
# Amazon). Google Cloud TTS requires every SSML document to be wrapped
# in a <speak> root element
# (https://cloud.google.com/text-to-speech/docs/ssml): the previous
# version sent bare <prosody> tags with no <speak> wrapper, Google
# rejected the synthesis (400 invalid XML), and the caller heard
# NOTHING on real call CA8b40d57f0c210bb1d62decd556cd0890 — while the
# first call with plain text (no SSML) was heard fine. Twilio's own
# changelog example shows inline tags only for ElevenLabs <phoneme>;
# for Google the <speak> wrapper is mandatory. The TwiML below pins
# ttsProvider="Google" and every token is a complete <speak> document,
# so a failed synthesis can no longer fail silently.
TTS_RATE = "85%"
GREETING_DELAY_S = 1.0

# No-response watchdog (run 6528c71c25c1, 2026-12-10): Twilio STT
# swallowed the single word "Zero", no prompt ever arrived, and the
# call sat silent forever. After asking a question, if no prompt/DTMF
# arrives within this window the question is re-asked once; after a
# second silent window the call ends politely with clinic guidance.
NO_RESPONSE_TIMEOUT_S = 22.0
# Speech-rate estimate for the watchdog grace (run 962d959633ed):
# Google TTS runs ~150 wpm at 100%; at the 85% SSML rate that is
# ~127 wpm, so 120 wpm is a conservative estimate. The spoken summary
# is ~52 words (~26 s) -- longer than the 22 s window -- and the
# watchdog used to fire mid-summary and re-ask the summary-confirm
# question while the summary was still playing. The watchdog window
# measures silence AFTER the agent stops speaking, so arm() adds the
# estimated speech time of the turn just sent.
SPEECH_WPM_EST = 120.0


def _estimate_speech_seconds(text: str) -> float:
    """Conservative spoken duration of a reply, in seconds."""
    return len((text or "").split()) / SPEECH_WPM_EST * 60.0


# Cut-off guard (run 5b295a2ef9cd, 2026-12-10): a caller who answers
# while the question is still playing (barge-in) never heard the whole
# question. A prompt arriving this soon after the question was sent is
# re-asked once instead of being consumed.
CUTOFF_GUARD_S = 1.5
# States in which the server has just asked a question and awaits an
# answer. START (greeting/consent) is watched by the watchdog but NOT
# by the cut-off guard: consent already has its own re-ask logic.
QUESTION_STATES = frozenset({
    State.RISKS, State.REDFLAG, State.CLASSIFY, State.FEBRILE_CHECK,
    State.SCALE_IPSS, State.SCALE_OABSS, State.SCALE_IIEF5, State.SUMMARY,
})
WATCHDOG_STATES = QUESTION_STATES | {State.START}


class NoResponseWatchdog:
    """One-shot-per-question no-response timer for a relay session.

    arm() starts a window while the session is in a waiting state;
    cancel() (on any prompt/DTMF) drops the window and resets the
    re-ask budget. On first expiry on_reask() runs and a second window
    starts; on second expiry on_give_up() runs. A stale task (old
    generation) never fires. The window is timeout_s PLUS the
    estimated speech time of the turn just sent (arm(utterance_s=...)),
    so the timer measures silence after the agent stops speaking, not
    from when the turn was sent -- a long turn can no longer be cut
    off by its own watchdog.
    """

    def __init__(self, timeout_s, still_waiting, on_reask, on_give_up):
        self.timeout_s = timeout_s
        self._still_waiting = still_waiting
        self._on_reask = on_reask
        self._on_give_up = on_give_up
        self._task = None
        self._gen = 0
        self._reasked = False
        # Grace added to the window for the turn just sent (see arm()):
        # the window measures silence AFTER the agent stops speaking.
        self._grace_s = 0.0

    async def arm(self, utterance_s=None):
        """Start a no-response window.

        utterance_s is the estimated speech time of the turn just
        sent: the window is timeout_s measured from when the agent
        STOPS speaking, so a long turn (the spoken summary runs
        ~26 s) is never interrupted by its own watchdog. Passing None
        keeps the previous grace (the re-ask window re-asks the same
        question, so its speech time is ~the same).
        """
        if self._task is not None:
            self._task.cancel()
            self._task = None
        if not self._still_waiting():
            return
        if utterance_s is not None:
            self._grace_s = max(0.0, utterance_s)
        self._gen += 1
        gen = self._gen
        self._task = asyncio.create_task(self._run(gen))

    def cancel(self):
        if self._task is not None:
            self._task.cancel()
            self._task = None
        self._reasked = False

    async def _run(self, gen):
        try:
            await asyncio.sleep(self.timeout_s + self._grace_s)
        except asyncio.CancelledError:
            return
        if gen != self._gen or not self._still_waiting():
            return
        if not self._reasked:
            self._reasked = True
            await self._on_reask()
            await self.arm()  # second window
        else:
            await self._on_give_up()


def _log_event(session_id: str, event: str, detail: str = ""):
    """One line per relay event (prompt / interrupt / dtmf / watchdog /
    cut-off re-ask) so a future stall is diagnosable from the log alone."""
    ts = datetime.now(timezone.utc).isoformat()
    print(f"[{ts}] {session_id} event={event} {detail}".strip(),
          flush=True)


def _wrap_ssml(chunk: str) -> str:
    """Slow one spoken chunk to 85% speaking rate. The chunk is a
    complete SSML document (<speak> root required by Google TTS);
    each chunk is synthesized separately, so the wrapper is applied
    per chunk, not per turn."""
    body = escape(chunk)
    return f'<speak><prosody rate="{TTS_RATE}">{body}</prosody></speak>'


async def _wait_for_media_ready() -> None:
    """Wait for the call's media path to be fully established before
    the first greeting is spoken. The first real call's opening words
    were clipped because the greeting went out the instant the
    WebSocket opened; a server-side pause is the reliable fix (an
    SSML <break> cannot help if synthesis itself fails)."""
    await asyncio.sleep(GREETING_DELAY_S)


async def _close_after(websocket: WebSocket, session_id: str, delay: float):
    """End the call cleanly once the session is over: wait for the last
    spoken reply to finish playing, then close the WebSocket (Twilio
    ends the call when the relay socket drops)."""
    await asyncio.sleep(delay)
    session = active_sessions.get(session_id)
    if session is not None and session.state == State.END:
        try:
            await websocket.close()
        except Exception:
            pass


def _maybe_end_call(websocket: WebSocket, session_id: str, reply: str):
    """After a reply that leaves the session in END, schedule a clean
    hang-up once the reply has finished playing (~12 chars/s at the
    85% TTS rate, plus a 2s buffer)."""
    session = active_sessions.get(session_id)
    if session is None or session.state != State.END:
        return
    delay = len(reply) / 12.0 + 2.0
    asyncio.create_task(_close_after(websocket, session_id, delay))


@app.websocket("/relay")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    session_id = None
    # Last question sent on this connection (for the cut-off guard):
    # sent_at is a monotonic timestamp, reasked records the one
    # guard re-ask allowed per question, interrupt_at records the first
    # barge-in that arrived while this question was playing (None if
    # the caller let it play out).
    pending_question = {"sent_at": None, "reasked": False,
                        "interrupt_at": None}

    def _note_question_sent(reasked: bool = False):
        sess = active_sessions.get(session_id) if session_id else None
        if sess is not None and sess.state in QUESTION_STATES:
            pending_question["sent_at"] = time.monotonic()
            pending_question["reasked"] = reasked
            pending_question["interrupt_at"] = None
        else:
            pending_question["sent_at"] = None
            pending_question["reasked"] = False
            pending_question["interrupt_at"] = None

    async def _watchdog_reask():
        sess = active_sessions.get(session_id) if session_id else None
        if sess is None:
            return
        reply = sess._s("no_response_reask") + sess._current_question()
        sess._log_interaction("ai", reply)
        _log_event(session_id, "watchdog-reask",
                   f"state={sess.state.name}")
        _note_question_sent(reasked=True)
        await _send_reply(websocket, reply)

    async def _watchdog_give_up():
        sess = active_sessions.get(session_id) if session_id else None
        if sess is None:
            return
        reply = sess._s("no_response_end")
        sess.state = State.END
        sess._log_interaction("ai", reply)
        _log_event(session_id, "watchdog-end",
                   f"state={sess.state.name}")
        await _send_reply(websocket, reply)
        _maybe_end_call(websocket, session_id, reply)

    watchdog = NoResponseWatchdog(
        NO_RESPONSE_TIMEOUT_S,
        still_waiting=lambda: (
            session_id is not None
            and session_id in active_sessions
            and active_sessions[session_id].state in WATCHDOG_STATES),
        on_reask=_watchdog_reask,
        on_give_up=_watchdog_give_up,
    )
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
                await _wait_for_media_ready()
                _note_question_sent()
                await _send_reply(websocket, first_prompt, first=True)
                await watchdog.arm(
                    utterance_s=_estimate_speech_seconds(first_prompt))

            elif msg_type == "prompt":
                if session_id and session_id in active_sessions:
                    session = active_sessions[session_id]
                    prompt_text = data.get("voicePrompt") or data.get("text") or ""
                    watchdog.cancel()
                    _log_event(session_id, "prompt", repr(prompt_text[:120]))
                    interrupted = pending_question["interrupt_at"]
                    if (pending_question["sent_at"] is not None
                            and interrupted is not None
                            and not pending_question["reasked"]
                            and session.state in QUESTION_STATES
                            and (interrupted - pending_question["sent_at"]) < CUTOFF_GUARD_S
                            and detect_language_switch(prompt_text) is None
                            and not session.check_deterioration(prompt_text)):
                        # Cut-off question (run 5b295a2ef9cd): the caller
                        # barged in before they could have heard the whole
                        # question. Re-ask it once; do not consume the
                        # answer. (The guard keys on the interrupt, not
                        # on prompt speed: a fast answer with no
                        # interrupt means the caller heard the question.)
                        pending_question["reasked"] = True
                        reply = (session._s("reask_cutoff")
                                 + session._current_question())
                        session._log_interaction("user", prompt_text)
                        session._log_interaction("ai", reply)
                        _log_event(
                            session_id, "cutoff-reask",
                            f"state={session.state.name} "
                            f"interrupt_after={(interrupted - pending_question['sent_at']) * 1000:.0f}ms")
                        _note_question_sent(reasked=True)
                        await _send_reply(websocket, reply)
                        await watchdog.arm(
                            utterance_s=_estimate_speech_seconds(reply))
                        _maybe_end_call(websocket, session_id, reply)
                        continue
                    reply = await asyncio.to_thread(session.handle, prompt_text)
                    _note_question_sent()
                    await _send_reply(websocket, reply)
                    await watchdog.arm(
                        utterance_s=_estimate_speech_seconds(reply))
                    _maybe_end_call(websocket, session_id, reply)

            elif msg_type == "interrupt":
                # Barge-in: stop current speech. Record when it arrived:
                # the cut-off guard keys on an interrupt that landed
                # while the current question was still playing.
                _log_event(session_id, "interrupt")
                if (pending_question["sent_at"] is not None
                        and pending_question["interrupt_at"] is None):
                    pending_question["interrupt_at"] = time.monotonic()
                await websocket.send_json({"type": "text", "token": "", "last": True})

            elif msg_type == "dtmf":
                if session_id and session_id in active_sessions:
                    session = active_sessions[session_id]
                    digit = str(data.get("digit", ""))
                    watchdog.cancel()
                    _log_event(session_id, "dtmf", f"digit={digit}")
                    reply = await asyncio.to_thread(session.handle_dtmf, digit)
                    _note_question_sent()
                    await _send_reply(websocket, reply)
                    await watchdog.arm(
                        utterance_s=_estimate_speech_seconds(reply))
                    _maybe_end_call(websocket, session_id, reply)

            elif msg_type == "disconnect":
                _log_event(session_id, "disconnect")
                break
            # Unknown message types are ignored.

    except WebSocketDisconnect:
        pass
    finally:
        watchdog.cancel()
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
            "reason": "calls_disabled",
            "detail": "Outbound calls are currently disabled. The agent number +1 (877) 588-7785 is live — you can test the live agent right now in your browser: https://urotriage.nasforth.shop/demo. Your request is recorded as pending."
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
    # ttsProvider="Google": the default (ElevenLabs) supports only the
    # <phoneme> SSML tag, so <prosody rate> would be ignored there.
    # Google TTS honors <prosody rate="85%"> and <break> in the text
    # tokens the relay sends. language="en-US" is the default, stated
    # explicitly. No welcomeGreeting: the server speaks the greeting.
    twiml = (f'<Response><Connect><ConversationRelay url="{ws_url}" '
             f'ttsProvider="Google" language="en-US"/>'
             f'</Connect></Response>')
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
