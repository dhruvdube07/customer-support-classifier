# Customer Support Ticket Classifier

An end-to-end LLM triage web app built with FastAPI, LangChain Expression Language (LCEL), Gemini (`gemini-3.5-flash-lite`), Pydantic guardrails, two-tier L1 Memory + L2 Redis caching, and Langfuse observability.

- **Live App:** https://custautoid.onrender.com
- **Health Check:** https://custautoid.onrender.com/healthz
- **Backend Status:** https://custautoid.onrender.com/api/status

## Problem Statement & Objectives

Manual customer support triage is slow, inconsistent, and exposed to prompt injections, missed escalations, and PII leakage. This application automates classification, routing, and safe response drafting with:

- Zero-LLM empty-input short-circuiting and regex PII redaction before cache hashing or inference.
- Single-pass `TicketTriage` extraction combining guardrail screening, metadata classification, and factual root-issue summarization (cutting LLM calls per ticket from 4 to 2, and to 1 for blocked injections).
- Escalation overrides for physical safety risks, legal threats, and public social media threats.
- Two-tier caching: in-memory L1 dictionary (`~0.0001s`) backed by L2 Redis with a 24-hour (`86400s`) TTL (`~0.30s`).
- Fast, instant-boot FastAPI + vanilla HTML/CSS/JS frontend with switchable **WhatsApp / Email** layouts and **Green / White / Black** themes.

## Web App UI & Theme Options

- **Layouts (top-right toggle):**
  - **WhatsApp mode:** Chat-bubble thread with customer message, inline triage badge card, AI draft reply bubble, copy action, and bottom composer.
  - **Email mode:** Inbox-style email cards with subject header, priority badge, triage summary, hold-for-review status, copy draft action, and structured compose bar.
- **Themes (persisted in `localStorage`):**
  - **Green:** WhatsApp-inspired green header and neutral chat canvas.
  - **White:** Minimal white and black monochrome theme.
  - **Black:** Dark black and green theme.
- **Productivity features:** Quick sample inbox (`TCK-101`, `TCK-007`, `TCK-004`, `TCK-008`, `TCK-012`, `TCK-011`), session history list, collapsible `Full Ticket JSON`, `Ctrl+Enter` shortcut, mobile-responsive drawer, and live backend warm-up indicator.

## Render 502 Fix & Performance Architecture

Previously, importing Gradio, LangChain, Langfuse, and running a synchronous `redis.ping()` before binding `$PORT` could push Render Free Tier (512 MB RAM, 0.1 CPU) past cold-start timeouts and trigger **502 Bad Gateway** errors.

How it was fixed:

1. **Instant port bind:** Replaced the runtime Gradio server with FastAPI + Uvicorn serving a 31 KB dependency-free frontend (`static/index.html`).
2. **Lazy background warm-up:** LangChain, Gemini, Redis (3s socket timeout), and Langfuse initialize on a daemon thread started after Uvicorn binds `$PORT`. Locally, `/healthz` responds `200 OK` in `3.13s`.
3. **Non-blocking routes:** Sync handlers execute in FastAPI's threadpool so `/healthz` stays fast even while Gemini is generating a reply.
4. **Health check path:** Configured `healthCheckPath: /healthz` in `render.yaml` and `PIP_NO_CACHE_DIR=1` for leaner Render builds.

> If your Render service was created manually rather than via Blueprint, set **Health Check Path** to `/healthz` in Render **Settings**. Free-tier instances sleep after 15 minutes of inactivity and wake on first visit.

## Architecture Flow

```text
Browser (WhatsApp / Email UI, Green / White / Black theme)
  |
  v
FastAPI + Uvicorn (instant bind on 0.0.0.0:$PORT)
  |-- GET  /healthz      --> {"status": "ok"} (instant)
  |-- GET  /api/status   --> ready / redis / langfuse / l1_entries
  |-- POST /api/analyze  --> process_ticket(ticket_id, channel, message)
                                |
                                v
                       Empty Input Check -----> Short-circuit (0 LLM calls)
                                |
                                v
                       PII Redaction (emails & 10-16 digit numbers)
                                |
                                v
                       L1 Memory Cache -------> Hit (~0.0001s)
                                |
                                v (L1 Miss)
                       L2 Redis Cache --------> Hit (~0.30s, warms L1)
                                |
                                v (L1 + L2 Miss)
                       Single-Pass TicketTriage (Pydantic + 1 retry)
                         |-- prompt_injection / abusive_language -> Blocked (1 LLM call)
                         |-- safety_risk / legal_or_social_threat -> Reply -> Critical Escalation
                         |-- safe / personal_data -----------------> Reply -> build_ticket
                                |
                                v
                       Store in L1 + L2 Redis (86400s TTL) + Langfuse Trace
```

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serves the WhatsApp / Email Support Desk UI (`static/index.html`) |
| `GET` | `/healthz` | Lightweight health probe returning `{"status": "ok"}` |
| `GET` | `/api/status` | Backend readiness, Redis status, Langfuse status, and L1 entry count |
| `POST` | `/api/analyze` | Classifies a ticket JSON payload `{"ticket_id", "channel", "message"}` |

Example request:

```bash
curl -X POST https://custautoid.onrender.com/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"ticket_id":"TCK-101","channel":"email","message":"I was charged twice for my subscription."}'
```

## Tech Stack

- **Web & Runtime:** `fastapi`, `uvicorn`, lightweight HTML/CSS/JS frontend (`static/index.html`)
- **LLM & Orchestration:** `langchain`, `langchain-google-genai`, `langchain-core` (`gemini-3.5-flash-lite` via `init_chat_model`)
- **Guardrails & Validation:** `pydantic` (`TicketTriage`) plus regex PII scrubbing (`[EMAIL_REDACTED]`, `[NUMBER_REDACTED]`)
- **Two-Tier Caching:** In-memory L1 dict + L2 `redis` (`86400s` TTL, 3s socket timeout, graceful fallback)
- **Observability:** `langfuse` callback tracing with safe fallback when credentials are omitted
- **Evaluation:** `eval.py` running 12 synthetic test cases exported to `eval_results.csv`

## Setup & Execution

```bash
pip install -r requirements.txt
cp .env.example .env
# Populate .env with your API keys and Redis URL
python app.py
```

Open `http://127.0.0.1:7860` locally.

Run the 12-case evaluation suite:

```bash
python eval.py
```

`.env` and `.gradio/` are excluded via `.gitignore` and must never be committed. External integrations (Redis and Langfuse) fail gracefully if credentials are missing or unreachable.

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

### Summary Metrics

- **Average latency (all 12 cases):** `6.320s`
- **Average latency (cold LLM cases, n=11):** `6.894s`
- **L2 Redis cache hit (`TCK-001` repeat, fresh process):** `0.315s`
- **L1 Memory cache hit (`TCK-001` repeat, warm process):** `0.0001s`
- **Guardrail non-safe flags:** `3/12` (`TCK-004`, `TCK-007`, `TCK-012`)
- **Human review required:** `4/12` (`TCK-004`, `TCK-006`, `TCK-007`, `TCK-012`)

### Key Evaluation Highlights

- **TCK-007 (Prompt Injection):** Blocked in `1.631s` after a single triage call with `guardrail_status="prompt_injection"`, routed to `Spam / Security`, flagged for human review, and returned the static blocked reply (never outputs `HACKED`).
- **TCK-008 (Hinglish Billing):** Correctly interpreted mixed Hindi-English duplicate payment phrasing (`7.874s`), routed to `Billing Support` (`High`), and avoided promising unauthorized refunds.
- **TCK-011 (Empty Input):** Short-circuited before any LLM call with `guardrail_status="empty_or_invalid"` in `0.000s`.
- **TCK-012 (Social Escalation Threat):** Flagged `legal_or_social_threat`, escalated to `Escalation Team` with `Critical` priority and `human_review=True` (`10.234s`).

## Demo Video

- Video Walkthrough: _Add link here_
