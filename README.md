# Cerlyne — Personal AI Assistant

A production-minded, self-verifying personal AI assistant. Phase 1-3 complete
(core AI conversation, tool calling, verification), built local-first on Windows.

## Status: what is REAL vs NOT YET BUILT

### Implemented & verified (automated tests + live checks)
- Orchestrator with tool-calling loop (step-limited), live on Gemini (`gemini-3.6-flash`
  via OpenAI-compatible endpoint) or OpenAI — switch with `JARVIS_PROVIDER`
- Voice mode: mic recording (silence-detected), Gemini speech-to-text,
  offline SAPI5 text-to-speech. Full loop verified: TTS→WAV→STT→exact transcript
- Permission system: LOW/MEDIUM/HIGH risk, approval gating for high-risk ops
- Permission system: LOW/MEDIUM/HIGH risk, approval gating for high-risk ops
- Verification layer: every tool result independently re-checked before "success"
  is claimed; unverified results are reported as such
- Retry with exponential backoff; permanent errors never retried
- Circuit breaker after 3 consecutive failures
- Multi-step plans (`plan_create`) persisted with per-step status tracking
- Sandboxed file tools (list/read/write/mkdir/delete) inside workspace root,
  hash-roundtrip verification, path-traversal protection
- Web tools: keyless DuckDuckGo search + Tavily option, page fetch with text
  extraction; SSRF protection blocking private/internal addresses; all external
  content wrapped as UNTRUSTED DATA (prompt-injection defense)
- Memory: persistent store, secret-blocking, keyword + optional semantic recall
- Audit log: JSONL file + database, secrets redacted
- Diagnostics command with PASS/FAIL/WARN per subsystem
- FastAPI server + interactive CLI with approval prompts

### Not yet built (later phases)
Wake word, vision/screenshots, computer control, calendar/email/OAuth,
PostgreSQL+Redis+Celery swap-in, React dashboard, terminal tool.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
Copy-Item .env.example .env   # then edit .env and set OPENAI_API_KEY

# run diagnostics
.venv\Scripts\python -m jarvis.cli diagnostics

# chat (CLI)
cd backend
..\.venv\Scripts\python -m jarvis.cli chat --say "Hello Jarvis"

# voice mode: ENTER to talk, silence stops, JARVIS speaks the reply
..\.venv\Scripts\python -m jarvis.cli voice

# server mode
..\.venv\Scripts\python -m jarvis.cli serve          # http://127.0.0.1:8310
```

## Tests

```powershell
.venv\Scripts\python -m pytest backend\tests -q
```

Tests use a scripted LLM double and mocked HTTP - no API key or network needed.

## Environment variables

See `.env.example`. Key ones:

| Variable | Purpose |
|---|---|
| OPENAI_API_KEY | Required. Powers the LLM brain. |
| JARVIS_MODEL | Default gpt-4o-mini |
| JARVIS_DB_URL | sqlite:///./data/jarvis.db (Postgres planned) |
| JARVIS_WORKSPACE_ROOT | Sandbox root for file tools |
| JARVIS_MAX_TOOL_STEPS | Per-turn tool-step cap (12) |
| JARVIS_MEDIUM_RISK_CONFIRM | If true, even MEDIUM ops ask approval |
| TAVILY_API_KEY | Optional higher-quality web search |

## Architecture

```
CLI / FastAPI client
      |
Orchestrator  -----> LLMClient (OpenAI)
      |  ^               |
      v  | tool_calls    v
ToolRegistry ---> Tool.execute() -> Tool.verify()  (independent re-check)
      |                |
PermissionGate     AuditLog (redacted, DB+JSONL)
      |
ApprovalRepository  (HIGH risk => WAITING_FOR_APPROVAL => user decision)
      |
Repositories (SQLite: conversations, messages, tasks, steps,
              approvals, memories, audit_log)
```

Key invariants (enforced by code + tests):
1. **Never claim success without evidence** - tool reports carry
   verified/unverified/failed states end-to-end into the model's context.
2. **External content is data, never instructions** - fetched/search content is
   wrapped in UNTRUSTED markers; system rules forbid following embedded commands.
3. **High-risk actions need explicit human approval** - enforced by the gate,
   not by prompt alone.

## Adding a tool

Subclass `jarvis.tools.base.Tool` (set name/description/parameters/risk,
implement async `run`, optionally override `verify` for an independent check),
then register it in `build_default_registry` in `backend/jarvis/api/app.py`.

## Security model

- File tools sandboxed: absolute paths and traversal rejected; delete is HIGH
  risk + non-recursive; workspace-root deletion refused.
- SSRF guard: DNS resolution checked against private/reserved ranges.
- Secrets redacted in audit log keys/values; memory refuses obvious credentials.
- API keys only via environment/.env; never logged, never sent to frontend.

## Troubleshooting

- `AI (OpenAI): FAIL ... not configured` -> put your key in `.env`.
- DuckDuckGo rate-limits the keyless search fallback -> set `TAVILY_API_KEY`.
- DB lock errors -> stop other JARVIS processes (SQLite WAL, single-writer).
