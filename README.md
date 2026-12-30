# Customer Support Ticket Classifier

An end-to-end LLM triage application built with LangChain Expression Language (LCEL), Gemini (`gemini-3.5-flash-lite`), Pydantic guardrails, two-tier L1 Memory + L2 Redis caching, Langfuse observability, and a two-column Gradio web interface.

## Problem Statement & Objectives

Manual customer support triage is slow, inconsistent, and exposed to adversarial prompts, missed escalations, and PII leakage. This application automates classification, routing, and safe response drafting with:

- Zero-LLM empty-input short-circuiting and regex PII redaction before cache hashing or inference.
- Single-pass `TicketTriage` LLM extraction combining guardrail screening, metadata classification, and root-issue summarization (cutting LLM calls per ticket from 4 to 2, and to 1 for blocked injections).
- Escalation overrides for physical safety risks, legal threats, and public social media threats.
- Two-tier caching: in-memory L1 dictionary (`~0.0001s`) backed by L2 Redis with a 24-hour (`86400s`) TTL (`~0.294s`).
- Transient error retry with short backoff, Langfuse callback tracing, and a 12-case automated evaluation suite.

## Architecture Flow

```text
Input (ticket_id, channel, message)
  |
  v
Empty Input Check ---------> Short-circuit (General / Low / empty_or_invalid, 0 LLM calls)
  |
  v
PII Redaction (emails & 10-16 digit numbers)
  |
  v
L1 Memory Cache Lookup ----> Hit (~0.0001s, immediate return)
  |
  v (L1 Miss)
L2 Redis Cache Lookup -----> Hit (~0.294s, warms L1, immediate return)
  |
  v (L1 + L2 Miss)
Single-Pass TicketTriage Chain (Pydantic + 1 retry with backoff)
  |-- prompt_injection / abusive_language --> Blocked immediately (1 LLM call, Spam / Security)
  |-- safety_risk / legal_or_social_threat -> RunnableBranch Reply -> Force Critical Escalation
  |-- safe / personal_data -----------------> RunnableBranch Reply -> build_ticket
  |
  v
RunnableBranch Router:
  - spam / injection -> Static blocked reply
  - legal / Critical -> Escalation Team
  - Billing ----------> Billing Support
  - Technical --------> Technical Support
  - Default ----------> General Support
  |
  v
Store in L1 + L2 Redis (86400s TTL) + Langfuse Trace + Gradio UI
```

## Tech Stack & Key Features

- **LLM & Orchestration:** `langchain`, `langchain-google-genai`, `langchain-core` (`gemini-3.5-flash-lite` via `init_chat_model(..., temperature=0)`)
- **Guardrails & Validation:** Merged `TicketTriage` Pydantic schema plus regex PII redaction (`[EMAIL_REDACTED]`, `[NUMBER_REDACTED]`)
- **Two-Tier Caching:** Process-local L1 dictionary in front of L2 `redis` (86,400s TTL), both gracefully falling back if Redis is unavailable
- **Observability:** `langfuse` callback tracing with safe fallback when credentials are omitted
- **UI:** `gradio` two-column `gr.themes.Soft()` interface with status badges, `Analyze Ticket` / `Clear` controls, clickable examples, and collapsible `Full Ticket JSON`
- **Evaluation:** `eval.py` running 12 synthetic test cases exported to `eval_results.csv`

## Setup & Execution

```bash
pip install -r requirements.txt
cp .env.example .env
# Populate .env with your API keys and Redis URL
python app.py
```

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
- **L2 Redis cache hit (`TCK-001` repeat, fresh process):** `0.294s` (~40x faster than cold `11.804s`)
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
