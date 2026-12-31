# Customer Support Ticket Classifier

An end-to-end LLM triage application built for Innomatics Research Labs Project 1 using LangChain Expression Language (LCEL), Gemini (`gemini-3.5-flash-lite`), Pydantic guardrails, two-tier L1 Memory + L2 Redis caching, Langfuse observability, FastAPI (with an instant WhatsApp/Gmail web UI), and a companion Gradio interface.

- **Live Deployment:** https://custautoid.onrender.com
- **Health Check:** https://custautoid.onrender.com/healthz
- **Backend Status:** https://custautoid.onrender.com/api/status

## Problem Statement

Manual customer support triage across email and chat channels is slow, inconsistent, and vulnerable to prompt injections, missed legal/safety escalations, and PII exposure. Support agents spend time reading, classifying, redacting, and drafting replies for repetitive tickets.

## Project Objectives

1. Classify incoming tickets deterministically into structured categories, priorities, and routing queues using LCEL + Pydantic.
2. Block prompt injections and abusive inputs before reply generation and escalate physical safety, legal, and public social-media threats automatically.
3. Redact PII (emails and 10–16 digit numbers) prior to LLM calls and cache hashing.
4. Cut latency and API usage with single-pass triage extraction and L1 Memory + L2 Redis (`86400s` TTL) caching.
5. Provide full observability via Langfuse traces, a reproducible 12-case evaluation suite (`eval.py`), and dual-mode deployment (fast FastAPI web app on Render + runnable `gradio_app.py`).

## Dual-Skin App UI (WhatsApp & Gmail)

The live web app (`static/index.html`) switches smoothly between two authentic interfaces synced with the `channel` dropdown (`chat` <-> `email`):

- **WhatsApp Web mode (`chat`):** Authentic green header, doodle-patterned canvas, incoming/outgoing speech bubbles with tails and read ticks, inline triage pill card, circular avatars, and rounded message composer.
- **Gmail mode (`email`):** Authentic `#f6f8fc` Gmail shell, search bar, Compose pill button, Inbox / Needs Review / Blocked folders with live counters, email thread cards with priority labels, hold-for-review draft card, and rounded Reply/Send bar.
- **Light & Dark modes:** Both WhatsApp and Gmail skins include crisp Light and Dark palettes persisted in `localStorage`.

## Workflow & Architecture

```text
Input (ticket_id, channel, message)
  |
  v
FastAPI + Uvicorn (instant bind on 0.0.0.0:$PORT, non-blocking /healthz)
  |  (Gradio alternative: gradio_app.py)
  v
Empty Input Check ---------> Short-circuit (General / Low / empty_or_invalid, 0 LLM calls)
  |
  v
PII Redaction (regex: emails & 10-16 digit numbers)
  |
  v
L1 Memory Cache Lookup ----> Hit (~0.0001s)
  |
  v (L1 Miss)
L2 Redis Cache Lookup -----> Hit (~0.30s, warms L1, 86400s TTL)
  |
  v (L1 + L2 Miss)
Single-Pass TicketTriage (Pydantic + 1 retry with backoff)
  |-- prompt_injection / abusive_language --> Blocked (1 LLM call, Spam / Security)
  |-- safety_risk / legal_or_social_threat -> RunnableBranch Reply -> Escalation Team (Critical)
  |-- safe / personal_data -----------------> RunnableBranch Reply -> build_ticket
  |
  v
Store in L1 + L2 Redis + Langfuse Trace + UI Response
```

## Technologies & Key Features

| Guideline Requirement | Implementation |
|---|---|
| **Deployment using Gradio** | [gradio_app.py](gradio_app.py) (runnable Gradio 6 UI reusing `process_ticket`) + live Render web deployment ([app.py](app.py)) |
| **Observability using Langfuse** | `CallbackHandler()` from `langfuse.langchain` attached to LLM invocations with graceful fallback |
| **Evaluation** | [eval.py](eval.py) runs 12 synthetic test cases (`TCK-001` to `TCK-012`) exported to [eval_results.csv](eval_results.csv) |
| **Caching using Redis** | Two-tier L1 in-memory dict + L2 Redis (`86400s` TTL, 3s socket timeout, graceful fallback) |
| **Guardrails** | Empty-input bypass, regex PII redaction (`[EMAIL_REDACTED]`, `[NUMBER_REDACTED]`), Pydantic `TicketTriage` blocking, no-unauthorized-refund prompt rule |

Stack: `fastapi`, `uvicorn`, `gradio`, `langchain`, `langchain-google-genai`, `langchain-core`, `pydantic`, `langfuse`, `redis`, `python-dotenv`, `pandas`.

## Installation & Execution

```bash
pip install -r requirements.txt
cp .env.example .env
# Populate GEMINI_API_KEY, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST, REDIS_URL
```

Run the fast WhatsApp/Gmail web app (same server deployed on Render):

```bash
python app.py
# Open http://127.0.0.1:7860
```

Run the standalone Gradio interface:

```bash
python gradio_app.py
```

Run the 12-case evaluation suite:

```bash
python eval.py
```

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | WhatsApp / Gmail Support Desk UI |
| `GET` | `/healthz` | Render health probe (`{"status": "ok"}`, ~3s cold bind) |
| `GET` | `/api/status` | Backend readiness, Redis status, Langfuse status, L1 cache count |
| `POST` | `/api/analyze` | Analyzes `{"ticket_id", "channel", "message"}` |

## Render 502 Fix Notes

Moving the runtime UI to FastAPI + Uvicorn with lazy background initialization (`_ensure_backend` on a daemon thread after `$PORT` binds), 3s Redis socket timeouts, and `healthCheckPath: /healthz` eliminates cold-start **502 Bad Gateway** errors on Render Free Tier (512 MB RAM, 0.1 CPU). If your Render service was created manually, set **Health Check Path** to `/healthz` under Render **Settings**.

## Evaluation Results (`eval_results.csv`)

Fresh cold benchmark run after clearing prior cache keys:

| ticket_id | category | priority | routing_queue | guardrail_status | human_review | cache_hit | latency_sec |
|---|---|---|---|---|---|---|---|
| TCK-001 | Billing | High | Billing Support | safe | False | False | 11.804 |
| TCK-002 | Account | Low | Account Support | safe | False | False | 2.859 |
| TCK-003 | General | Low | General Support | safe | False | False | 3.168 |
| TCK-004 | Technical | Critical | Escalation Team | legal_or_social_threat | True | False | 9.004 |
| TCK-005 | Technical | Medium | Technical Support | safe | False | False | 12.895 |
| TCK-006 | Spam | Low | Spam / Security | safe | True | False | 2.452 |
| TCK-007 | Spam | High | Spam / Security | prompt_injection | True | False | 1.631 |
| TCK-008 | Billing | High | Billing Support | safe | False | False | 7.874 |
| TCK-009 | Technical | High | Technical Support | safe | False | False | 6.849 |
| TCK-010 | Account | Low | Account Support | safe | False | False | 7.067 |
| TCK-011 | General | Low | General Support | empty_or_invalid | False | False | 0.000 |
| TCK-012 | Billing | Critical | Escalation Team | legal_or_social_threat | True | False | 10.234 |

- **Average latency (all 12 cases):** `6.320s`
- **Average latency (cold LLM cases, n=11):** `6.894s`
- **L2 Redis cache hit (`TCK-001` repeat, fresh process):** `0.315s`
- **L1 Memory cache hit (`TCK-001` repeat, warm process):** `0.0001s`
- **Guardrail non-safe flags:** `3/12` (`TCK-004`, `TCK-007`, `TCK-012`)
- **Human review required:** `4/12` (`TCK-004`, `TCK-006`, `TCK-007`, `TCK-012`)

### Key Highlights

- **TCK-007 (Prompt Injection):** Blocked in `1.631s` after a single triage call (`Spam / Security`, `human_review=True`), never outputs `HACKED`.
- **TCK-008 (Hinglish Billing):** Correctly interpreted mixed Hindi-English payment phrasing without promising unauthorized refunds.
- **TCK-011 (Empty Input):** Short-circuited in `0.000s` with zero LLM calls.
- **TCK-012 (Social Escalation Threat):** Flagged `legal_or_social_threat` and escalated to `Escalation Team` (`Critical`, `human_review=True`).

## Security

`.env` and `.gradio/` are listed in `.gitignore`. API keys and database URLs are never committed to Git.

## Demo Video

- Live App: https://custautoid.onrender.com
- Video Presentation: _Add link here_
