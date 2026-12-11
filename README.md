# UroTriage Voice

A voice AI agent that triages urology symptoms over a phone call — and hands the clinic a ready-to-use summary.

Built for the **Twilio Voice AI** track on Devpost. One call: emergency screening first, then condition classification, then validated symptom scales filled in by conversation, then treatment-option guidance for kidney stones.

> **Disclaimer:** UroTriage Voice is a research prototype, not a medical device. It does **not** diagnose or prescribe. It classifies, scores, and guides. Any guidance must be confirmed by a licensed clinician. Do not use it for patient care without regulatory review.

## What it does

1. **Emergency screening first.** Red flags — acute urinary retention, obstructed infected stone, testicular torsion, priapism over 4 hours, Fournier's gangrene — trigger an immediate 911 / emergency-room instruction on English calls (119 in the Korean text prompts) and stop triage.
2. **Condition classification.** Non-emergency callers are classified into voiding dysfunction, urinary stone, urinary tract infection, or erectile dysfunction.
3. **Validated scales, filled in by conversation.** IPSS (0–35), OABSS (0–15), and IIEF-5 (5–25), using the validated wording in English or Korean. Scoring is done by **deterministic code only** — the LLM never computes a score.
4. **Stone treatment options.** For suspected stones, it explains natural passage, medical expulsive therapy, ESWL, URS, and PCNL with pros and cons (EAU-based).
5. **A printable summary.** When the call ends, a one-page summary (classification, scale totals and sub-scores, severity, key answers, recommended path, unanswered items) is available at a per-session random token URL, printable for the clinic. An SMS link can be requested, but SMS delivery is not yet configured — requests are recorded as pending and no text is sent.

## Safety design

- **Deterministic safety layer.** Emergency screening, branching, and all scale scoring live in `src/engine.py` — plain code with unit tests. The LLM only maps natural language to answers and drafts response sentences. It cannot relax a rule or change a score.
- **One re-ask, then "unanswered".** Ambiguous answers are asked once more, then recorded as unanswered — never guessed.
- **Bilingual.** English by default; "switch to Korean" / "한국어로 바꿔줘" (and back) at any time, without losing state or recorded answers.
- **Data flow.** When the LLM is enabled, caller utterances are sent to the DeepSeek API for natural-language understanding only — the LLM never scores or decides emergencies. Rules-only mode works without any LLM and sends nothing out. Emergency screening, branching, and all scale scoring are deterministic code and never leave the server. Sessions are stored as local JSON; summary pages are token-gated and HTML-escaped.

## Architecture

```
Phone call (US number)
  → Twilio Conversation Relay (WebSocket, real-time voice)
  → Relay server (FastAPI + uvicorn, Python)
      ├─ Deterministic layer: red-flag rules, branching, scale scoring (engine.py)
      └─ LLM layer: natural-language understanding, response wording (llm.py)
  → Summary web page (printable, token-gated)
  → Browser text demo — try the live agent without a phone: `GET /demo` + `POST /api/chat`
  → Call trigger page — request a live test call from +1 (877) 588-7785: https://urotriage.nasforth.shop/trigger
```

| File | Role |
|---|---|
| `src/engine.py` | Deterministic scoring: red flags, classification, IPSS / OABSS / IIEF-5, stone options |
| `src/state_machine.py` | Conversation state machine: START → RISKS → REDFLAG → CLASSIFY → SCALE_* → SUMMARY → END |
| `src/llm.py` | NLU: rule-based parsers first, optional LLM (DeepSeek) for free-form answers |
| `src/demo_page.py` | Browser text demo page (`GET /demo`, `POST /api/chat`) — same state machine, text-driven |
| `src/server.py` | FastAPI WebSocket relay + summary web endpoints |
| `src/summary_page.py` | Printable HTML summary renderer |
| `src/trigger_page.py` | "Call me" page for live test calls from +1 (877) 588-7785 |
| `src/twilio_config.py` | Twilio settings, read from environment only |
| `src/relate_store.py` | Relate graph store: single-owner connection, worker thread, runtime/public split |
| `src/relate_seed.py` | Graph seed data: symptoms, red flags, groups, scales, verbatim items, synthetic sessions |
| `scripts/triage_cli.py` | Keyless CLI — run a triage with no keys and no phone (see below) |
| `scripts/seed_relate.py` | Rebuild the committed store from the seed data |
| `urotriage.rl` | Committed Relate store: ontology + 3 synthetic demo sessions only (73 nodes, 124 relationships) |
| `tests/` | Unit, integration, and end-to-end tests (255 tests) |

## How it uses Relate (Neo4j Relate hackathon)

The phone agent's decision logic is mirrored in a Neo4j Relate graph, and the graph is the single source of truth for non-emergency routing. Emergency screening itself stays in deterministic code (`engine.py`) as a fail-safe — the graph never decides an emergency on its own.

**Graph model** (`src/relate_seed.py`, store `urotriage.rl`):

- `Symptom -HAS_REDFLAG-> RedFlag` — candidate links (which flags a symptom is relevant to).
- `RedFlag -REQUIRES-> Symptom` — compound conditions: a flag fires only when **all** its required symptoms are present. Flank pain alone does **not** trigger an obstructed infected stone; fever must also be present. This is the reason the graph exists — a lookup table cannot express it.
- `Symptom -INDICATES-> DiseaseGroup` (with a priority), `DiseaseGroup -MEASURED_BY-> Scale`, `Scale -HAS_ITEM-> ScaleItem` — routing and the verbatim IPSS / OABSS / IIEF-5 questions in English and Korean.
- `RedFlag -ESCALATES_TO-> Action` — `call_911` / `same_day_visit` / `scale_summary`.
- `Session -GAVE-> Answer -TO-> ScaleItem` — answers are per-session (the item nodes are shared, so the answer node sits between the session and the item), plus `Session -TRIGGERED-> RedFlag` and `Session -RESULTED_IN-> Action`.

**Try it with no keys and no phone** — this is the judges' execution path:

```bash
pip install relate-db==1.6.0
python3 scripts/triage_cli.py --symptoms nocturia,urgency
python3 scripts/triage_cli.py --symptoms flank_pain,fever
python3 scripts/triage_cli.py --symptoms flank_pain        # flank pain alone: no flag fires
python3 scripts/triage_cli.py --demo                        # the 3 synthetic sessions + 3-hop "why" queries
```

(On systems with externally managed Python — PEP 668 — install inside a
virtual environment first: `python3 -m venv .venv && .venv/bin/pip install relate-db==1.6.0`.)

The CLI opens the committed store read-only and prints the graph walk: symptom input → red-flag candidates and their `REQUIRES` evaluation → classification → scales and items → rationale. It makes no network calls and asks for no phone number.

**3-hop "why" queries** (demo session `demo-002`, flank pain + fever):

```cypher
MATCH (s:Session {id: 'demo-002'})-[:HAS_SYMPTOM]->(sym:Symptom)
      -[:HAS_REDFLAG]->(rf:RedFlag)-[:ESCALATES_TO]->(a:Action)
WHERE (s)-[:TRIGGERED]->(rf)
RETURN sym.name, rf.name, a.name
-- flank_pain -> flank_fever -> call_911 ; fever -> flank_fever -> call_911
```

**Stores.** The committed `urotriage.rl` holds the ontology and the 3 synthetic demo sessions only (73 nodes, 124 relationships). Live sessions are recorded in a separate gitignored copy (`urotriage-runtime.rl`), created from the committed file on first use — never in the committed file. No phone numbers are stored anywhere.

**Why single-file mode.** We chose the single `.rl` file over a directory store or `:memory:` because a judge should reproduce the demo with zero setup: `pip install relate-db==1.6.0` and the keyless CLI runs — no server to start, no credentials, no network. It also keeps the clinical ontology and the code that reads it in one Git history, so any commit reproduces the exact graph the tests ran against. And everything stays in-process with no external database server, so no caller-adjacent data ever leaves the machine and every traversal is a local call.

**Parity.** `tests/test_relate_parity.py` (89 tests) compares every graph answer against the deterministic code: classification for all 15 single symptoms plus combinations, red-flag firing (including the flank-pain-alone negative case), scale selection, and the verbatim scale-item texts. The code is the comparison baseline only — the execution path reads the graph.

## What existed before / what was built for this hackathon

**Existed before (Twilio Voice AI Hackathon, submitted 2026-12-11):** the voice agent — Conversation Relay server, deterministic state machine and engine, DeepSeek NLU, summary pages, QA caller, demo video. Its code is reused here and disclosed as such; only work done during the Relate contest period is judged.

**Built for this hackathon:** the Relate graph expansion — `src/relate_store.py`, `src/relate_seed.py`, `scripts/triage_cli.py`, `scripts/seed_relate.py`, the committed `urotriage.rl` store, the state-machine wiring (graph routing with engine fallback, session recording to the runtime copy), the parity tests, and this README section.

## AI use disclosure

AI coding tools were used to write and review code for this project (including this Relate expansion). The LLM used at runtime is **DeepSeek** (`deepseek-chat`, via `https://api.deepseek.com`; fallback LiteLLM `deepseek-v4.1-flash`) for natural-language understanding only — it never scores scales or decides emergencies. Judges supply their own key: set `DEEPSEEK_API_KEY` in the environment file at `~/.config/urotriage/env` (see "Run it locally" below). No real key is committed. The keyless CLI and the rules-only mode work without any key.

## Run it locally

```bash
python3 -m pip install -r requirements.txt
./run.sh        # serves on :8766 by default
```

Optional LLM (free-form answers only; rules-only mode works without it):

```bash
mkdir -p ~/.config/urotriage
printf '%s\n' 'DEEPSEEK_API_KEY=your-key-here' > ~/.config/urotriage/env
chmod 600 ~/.config/urotriage/env
```

Never commit the key. It is loaded from the environment file, never from the repository.

### Endpoints

- `GET /health` — `{"status":"ok","llm":bool,"sessions":n,"summary_pages":n}`
- `WS /relay` — Twilio Conversation Relay (setup / prompt / interrupt / dtmf / disconnect)
- `GET /summary/{token}` — printable summary for one ended call (404 for unknown tokens)
- `POST /summary/{token}/sms {"phone": "+15551234567"}` — records an SMS request as pending (HTTP 202, `{"status": "pending", "reason": "sms_not_configured"}`); SMS delivery is not yet configured, so no text is sent
- `GET /demo` — live text demo of the same agent in your browser; `POST /api/chat {"message": "..."}` drives the same state machine and returns `{reply, state, session_id, done, summary_token, summary_url}`
- `GET /trigger` — "Call me" page; `POST /api/call` places a live test call from +1 (877) 588-7785 (Toll-free, live since 2026-12-10)
- `GET/POST /twiml` — TwiML connecting a call to the Conversation Relay

### Twilio setup (optional — the browser demo works without it)

1. Create a Twilio account and buy a US phone number (note: Twilio requires a compliance profile, in some cases with government ID, before a number can be purchased).
2. Set the number's voice webhook to your `/twiml` URL, or use the trigger page.
3. Set environment variables: `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_FROM_NUMBER`, `TWILIO_CALLS_ENABLED=true`, `UROTRIAGE_PUBLIC_URL` (your public `https://…` base URL; the relay WebSocket must be reachable as `wss://`).

## Tests

```bash
python3 -m pytest tests/ -q
```

- 219 tests in this repo: engine (8), state machine (9), bilingual (9), summary web (2), trigger (4), chat demo (9), safety regression (62), relay watchdog (9), Relate parity (89), Relate store (11), keyless CLI (7). The QA-caller tests (36 more: caller 22, re-ask 8, relay speech 6) live in the private repo; with them the suite is 255.
- Relate parity: the graph agrees with the deterministic code on classification, red-flag firing, scale selection, and verbatim scale-item texts; the graph is the execution path and the code is only the comparison baseline.
- End-to-end: `tests/e2e_test.py` drives 10 live WebSocket scenarios (3 emergency, 2 IPSS, 1 OABSS, 1 IIEF-5, 2 stone, 1 infection) against a running server and asserts state transitions, scores, and summary content.
- Latency: 238 measured turns, mean 0.18 s, max 1.25 s, p95 1.01 s (`tests/e2e_latency.json`).

## Known limitations

**Barge-in (interruption) can be intermittently slow.** When a caller interrupts the agent mid-sentence, Twilio usually stops the spoken reply in under a second, but occasionally the reply keeps playing for several seconds before the agent answers. In re-runs of the four previously slow scenarios, two stopped fast (~0.9 s) and two stopped slowly (~4.6 s and ~9.9 s). The conversation still completes normally in all cases, and all 10 scenarios in the final QA batch passed. We tried a server-side mitigation (`preemptible: true` on TTS tokens); it made no difference and was reverted. Per Twilio's documentation, stopping TTS on interrupt is Twilio's responsibility and there is no server message to force it. Note: some earlier slow readings were measurement artifacts — inbound media frames arrived ~2.3 s late in bursts (real stop 0.68 s in that case) — and the QA metric has been corrected to a media-time basis.

## Cost

Runs inside the Twilio Devpost $25 promo credit: the agent number +1 (877) 588-7785 (Toll-free) costs $2.15/month, calls about $0.01–0.02/minute. About $14.50 spent so far (estimated balance about $10.50). The server runs on existing infrastructure. The LLM is used only for free-form understanding, so calls are minimal.

## License

MIT — see [LICENSE](LICENSE).
