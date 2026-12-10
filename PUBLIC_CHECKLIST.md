# UroTriage Voice — public repo checklist

Target public repo: `mdjhlee86/urotriage-voice` (public, MIT).
Snapshot source: private repo `mdjhlee86/twilio-nocturia-hotline`, OCI
`/home/ubuntu/urotriage-server` (commit state as of 2026-12-10 stage 4).
Local snapshot: `~/workspace/urotriage-public/` (25 files, incl. browser demo).

> Status 2026-12-10: repo created and files pushed —
> https://github.com/mdjhlee86/urotriage-voice (public, MIT, 25 files).

## Secret / PII audit (2026-12-10)

Scanned the full snapshot for API keys, Twilio SID/token, real phone
numbers, names, addresses, and account emails. Result: clean.

- No `sk-` keys, no Twilio Account SID, no auth token in any file.
- Phone numbers present are only the fake example `+15551234567`
  (555 test range) in code, tests, and README.
- `src/twilio_config.py` reads all credentials from environment only.
- `run.sh` loads `~/.config/urotriage/env` (mode 600) and never commits it.
- `src/sessions/` (call session JSONs, `sms_requests.jsonl`) is excluded
  via `.gitignore` and was not copied into the snapshot.

## Included (25 files)

- `README.md` (public, English), `LICENSE` (MIT), `.gitignore`, `DESIGN.md`
- `src/`: engine.py, llm.py, server.py, state_machine.py, summary_page.py,
  trigger_page.py, twilio_config.py, demo_page.py (browser text demo)
- `tests/`: test_engine.py, test_state_machine.py, test_bilingual.py,
  test_summary_web.py, test_trigger.py, test_chat_demo.py, e2e_test.py, smoke_test.py,
  e2e_latency.json
- `requirements.txt`, `run.sh`, `urotriage.service`

Byte check: all `src/*.py` sha256 hashes match OCI
`/home/ubuntu/urotriage-server/src/*.py` exactly (verified 2026-12-10, stage 4).

No file exceeds 200KB, so GitHub API sync is possible — but prefer
`git push` for the public repo creation anyway (single history import).

## Excluded — do NOT publish

| File / dir | Reason |
|---|---|
| `HANDOFF.md` | Contains operator real name + home address (line 22) and internal history |
| `TESTS.md` | Internal build history (Cline run logs, operator notes) |
| `cline-task-*.txt` | Internal agent task files |
| `cline-run-*.log` | Internal run logs (OCI only) |
| `src/sessions/` | Call session JSONs + `sms_requests.jsonl` (user data) |
| `__pycache__/`, `*.pyc` | Build artifacts |
| `~/.config/urotriage/env` | DeepSeek API key (OCI only, mode 600, never committed) |
| Twilio Account SID / auth token | Environment only; not in any file |

## Public repo creation steps (after representative approval)

1. Create public repo `mdjhlee86/urotriage-voice` on GitHub (empty, no README).
2. `cd ~/workspace/urotriage-public && git init && git add -A && git commit -m "[Muse] Initial public release — UroTriage Voice"`
3. `git remote add origin git@github.com:mdjhlee86/urotriage-voice.git && git push -u origin main`
4. Verify on github.com: README renders, LICENSE shows MIT, no secrets
   in history (single fresh commit, so history is clean by construction).
5. Add the repo URL to the Devpost submission.

## Notes

- The live service URL in the submission (https://urotriage.nasforth.shop)
  is a deployment detail, not part of the repo.
- The US phone number (stage 4, pending) is configured via environment
  variables only; it must never be committed.
