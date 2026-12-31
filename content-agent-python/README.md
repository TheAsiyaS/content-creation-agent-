# AI Content Agent (Python + LangGraph)

A daily agent that finds the most *teachable* Agentic AI story of the day, researches it with tools, writes a LinkedIn + Instagram draft, and emails it to me for approval. Nothing is posted without a human saying yes.

Originally built in n8n; rebuilt in Python to own every decision in code: ranking, guardrails, memory, evals and deployment.

## What it does

1. **Collects** ~100 articles a day from 5 RSS feeds (Google News query, Hugging Face, LangChain, arXiv cs.MA, OpenAI).
2. **Dedupes before spending tokens:** drops anything already in memory or repeated in today's batch.
3. **Pre-scores in code** (source trust 40%, recency 35%, teaching keywords 25%) and keeps the top 12.
4. **LLM judge** scores those 12 on a 5-part rubric (educational, simplicity, real-life, novelty, trust) as JSON.
5. **Code picks the winner** with weights and thresholds. If nothing clears the bar, it emails "no strong topic" instead of forcing a weak post.
6. **Research agent** (LLM + Wikipedia + arXiv tools, max 5 steps, arXiv once) writes a sourced report.
7. **Topic dedupe** catches the same *idea* from a different article (aliases + word overlap).
8. **Writer** produces the LinkedIn post, Instagram carousel and a "claims to verify" list.
9. **Human-in-the-loop:** emails the draft; I approve or reject via the API. Topic is saved to memory.
10. **Error alerting:** any crash sends a "FAILED" email and is logged in the `runs` table.

## Architecture

```mermaid
flowchart TD
    S[Scheduler 7 AM / POST /run] --> F[fetch_feeds<br/>5 RSS feeds, per-feed failure tolerated]
    F --> P[prepare<br/>dedupe vs SQLite memory<br/>heuristic pre-score, keep top 12]
    P -->|0 candidates| N1[email: no new articles]
    P --> J[judge<br/>LLM scores rubric as JSON<br/>code applies weights + thresholds]
    J -->|nothing clears bar| N2[email: no strong topic]
    J --> R[research agent<br/>LLM tool loop: Wikipedia, arXiv<br/>step budget + per-tool limits]
    R --> C[check_topic<br/>parse header, verify source URL<br/>alias + Jaccard dedupe]
    C -->|duplicate / no topic| N3[email: skipped]
    C --> W[write<br/>LinkedIn + Instagram draft]
    W --> D[deliver<br/>email draft for approval<br/>save topic to memory]
    D --> H((Human approves<br/>POST /topics/id/approve))

    M[(SQLite<br/>content_memory, runs)] -.-> P
    M -.-> C
    D -.-> M
    X[runner: any exception] -.-> E[email: FAILED + run logged]
```

**Design principle:** the LLM *scores and writes*; code *decides*. Weights, thresholds, budgets and dedupe are deterministic and unit-tested, so behaviour is predictable and cheap to tune.

## Project layout

```
app/
  config.py        settings from .env (keys, feeds, thresholds)
  models.py        Pydantic data shapes; validates the judge's JSON
  feeds.py         fetch + clean RSS
  ranking.py       dedupe, pre-score, shortlist, pick_winner (pure functions)
  dedupe.py        "same idea?" check for topics
  parsing.py       defensive parsing of LLM output
  prompts.py       all prompts in one place
  tools.py         Wikipedia + arXiv tools (JSON Schema + Python fn)
  agent.py         the tool-calling loop with guardrails
  llm/             provider adapters: gemini.py (default), openai_compat.py, fake.py (tests)
  graph.py         LangGraph state machine wiring every node and branch
  memory.py        SQLite memory + run log
  notify.py        SMTP email / console outbox
  runner.py        run once with error alerting
  main.py          CLI (run now, dry run, daily schedule)
  api.py           FastAPI service + built-in scheduler
tests/             36 offline tests (ranking, dedupe, parsing, agent loop, every graph branch, API)
evals/             judge accuracy eval + draft quality checks
docs/HOW_IT_WORKS.md   plain-English walkthrough + interview Q&A
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # add GEMINI_API_KEY (+ SMTP for real email)

pytest                                                # 36 tests, no API key needed
python -m app.main --dry-run                          # one real run, email printed + saved to data/outbox/
python -m app.main                                    # one real run, real email
python -m app.main --schedule                         # daily at RUN_HOUR
```

### Run as a service (Docker)

```bash
docker compose up --build
# open http://localhost:8000/docs
curl -X POST localhost:8000/run          # trigger now
curl localhost:8000/runs                 # outcomes
curl -X POST localhost:8000/topics/1/approve
```

The container runs the API and the daily scheduler together. SQLite lives in `./data` (mounted volume) so memory survives restarts.

### Swap the LLM

```bash
LLM_PROVIDER=openai OPENAI_API_KEY=... OPENAI_MODEL=gpt-4o-mini
# or any OpenAI-compatible host (Groq, OpenRouter, Ollama):
OPENAI_BASE_URL=https://api.groq.com/openai/v1
```

To add another provider, write one adapter in `app/llm/` with `generate()` and `start_chat()`.

## Evals

```bash
python -m evals.run_eval judge                          # accuracy/precision/recall on 12 labelled articles
python -m evals.run_eval draft data/outbox/<file>.txt   # rule checks on a generated draft
```

Track results in this table every time you change a prompt or model:

| Date | Model | Judge accuracy | Precision | Recall | Notes |
|------|-------|----------------|-----------|--------|-------|
|      |       |                |           |        |       |

## n8n to Python mapping

| n8n node | Python |
|---|---|
| Daily 7AM trigger | `main.py --schedule` / `api.py` lifespan scheduler |
| 5 RSS Read + Merge | `feeds.fetch_all` |
| Content Memory (Data Table) | `memory.Memory` (SQLite) |
| Prepare Research Input | `ranking.dedupe` + `ranking.shortlist` |
| Rank Articles (Gemini judge) | `graph.judge` + `parsing.parse_judge_json` |
| Pick Best Article | `ranking.pick_winner` |
| AI Agent + Wikipedia + arXiv | `agent.run_agent` + `tools.py` |
| Extract Topic Details | `parsing.parse_report_header` |
| Check Duplicate Topic | `dedupe.check_duplicate` |
| Basic LLM Chain | `graph.write` |
| Save Content Memory + Send Email | `graph.deliver` |
| IF nodes | router functions in `graph.py` |
| Error workflow | `runner.run_once` try/except |

**Improvements over the n8n version:** source URL is verified against URLs the tools actually returned (not "any arxiv link"); per-tool call limits enforced in code; one failed feed no longer fails the run; email is sent before saving so a failed send doesn't burn the topic; run history table; approve/reject API; 36 tests; eval harness; provider-swappable.

## Roadmap

- LangGraph `interrupt()` for approval inside the graph instead of email + API
- Embedding-based topic dedupe (compare meaning, not words)
- Tracing with LangSmith or OpenTelemetry; token cost per run
- Auto-post to LinkedIn after approval
