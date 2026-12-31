# How it works (and how to defend it in an interview)

Read the files in this order. Each section says what the file does, the one idea to understand, and a question an interviewer might ask.

---

## 1. `config.py` — settings
Reads every setting from environment variables (a `.env` file locally). Secrets never go in code. All the "tune me" numbers (12 candidates, 3-day half-life, 0.60 bar) live here.

**Q: Why env vars?** The same code runs on my laptop, in Docker and in the cloud; only the environment changes. And keys never land in git.

## 2. `models.py` — data shapes
Pydantic classes for every object that moves through the pipeline. The important one is `JudgeScore`: the LLM returns JSON, and the validator clamps any weird value ("9", "abc", null) to 1–5.

**Q: How do you handle unreliable LLM output?** Validate at the boundary. Every LLM response is parsed into a typed model; bad rows are clamped or dropped, and if nothing usable comes back the system falls back instead of crashing.

## 3. `feeds.py` — collecting articles
Fetches each RSS feed with a timeout, strips HTML, tags each article with a source type (official / engineering / research / news). If one feed fails, the others still run, and the failure is listed in the email.

## 4. `ranking.py` — the cheap filter (most important file)
Pure functions, no AI:
- `dedupe`: drop URLs already in memory and duplicates within today's batch. Runs **before** the LLM, so we never pay to judge old news.
- `pre_score`: `0.4 × source trust + 0.35 × recency + 0.25 × keywords`. Recency halves every 3 days.
- `shortlist`: keep the top 12.
- `pick_winner`: `final = 0.8 × judge score + 0.2 × pre-score`, then thresholds (final ≥ 0.60, educational ≥ 3, novelty ≥ 3).

**Q: Why not let the LLM pick the winner?** The LLM scores; code decides. That makes behaviour predictable, testable and tunable without prompt changes. It's also cheaper: a heuristic filter cuts ~100 articles to 12 before any tokens are spent.

**Q: What if the judge fails?** `judge_rows=None` → fall back to the best pre-scored article and flag it in the email. Graceful degradation.

## 5. `dedupe.py` — same idea, different article
Three checks, cheapest first: same URL, shared alias (MCP = Model Context Protocol), or Jaccard word overlap ≥ 0.5 after removing generic words.

**Q: Limitation?** Word overlap misses synonyms. Next step is embeddings (cosine similarity on meaning). I kept it rule-based first because it's explainable and needs no extra model.

## 6. `parsing.py` — reading LLM text
Extracts the JSON array from the judge (even inside ```json fences) and the `TOPIC / SUMMARY / SOURCE_URL` header from the report. The source URL is marked **verified** only if it's the winning article's link or a URL a tool actually returned.

**Q: How do you reduce hallucinated sources?** I record every URL the tools return and compare the model's citation against that set. Unverified links get a warning at the top of the email.

## 7. `llm/` — swappable providers
`base.py` defines the interface: `generate()` for one-shot calls and `start_chat()` for tool-calling sessions. `gemini.py` and `openai_compat.py` implement it; `fake.py` returns scripted answers for tests.

**Q: How would you switch to Claude or a local model?** Write one adapter file. Nothing else changes. That's the Adapter pattern plus dependency injection.

## 8. `tools.py` — what the agent can do
Two tools, each = JSON Schema (what the model sees) + Python function (what actually runs). Wikipedia for concepts, arXiv for papers. arXiv is limited to one call **in code**, not just in the prompt.

## 9. `agent.py` — the agent loop (the "agentic" part)
```
send task → model replies
while model asks for tools:
    run each tool (check limits, catch errors)
    send results back → model replies
    if over step budget: answer "stop, write the report" and exit
```
**Q: What makes this an agent and not a chain?** The model decides at runtime which tools to call and when to stop. The code sets the boundaries: step budget, per-tool limits, errors returned as data.

**Q: Prompt injection?** Tool output is internet text. The system prompt says to treat it as data, outputs are truncated, tools are read-only, and nothing is published without human approval.

## 10. `graph.py` — the workflow (LangGraph)
Each n8n node becomes a function that takes `state` and returns updates. Each IF node becomes a router function. `build_graph(deps)` wires them up.

**Q: Why LangGraph instead of plain Python?** Explicit branching, inspectable state per step, and it supports what I'd add next: loops, retries, checkpointing and `interrupt()` for human approval inside the graph.

**Q: How do you test something that calls an LLM?** Dependency injection. `Deps` holds the LLM, memory, notifier and feed fetcher; tests pass a FakeLLM, in-memory SQLite and fake feeds, so every branch runs offline in under a second.

## 11. `memory.py` — long-term memory
SQLite: `content_memory` (topics drafted, with Drafted/Approved/Rejected status) and `runs` (outcome of every run). One file, no server, mounted as a Docker volume.

**Q: Why SQLite and not Postgres?** One writer, a few rows a day. SQLite is the right size; the `Memory` class hides it, so swapping to Postgres touches one file.

## 12. `notify.py`, `runner.py`, `main.py`, `api.py` — running it
- `notify.py`: SMTP email, or print to console in dry-run.
- `runner.py`: runs the graph inside try/except. Any crash → "FAILED" email + logged run. (Replaces the n8n error workflow.)
- `main.py`: CLI — run now, dry run, or daily schedule.
- `api.py`: FastAPI — `/health`, `/run`, `/runs`, `/topics`, approve/reject. Starts the daily scheduler on boot.

## 13. `tests/` and `evals/`
- **Tests** prove the code is correct (36, offline, deterministic).
- **Evals** measure whether the LLM behaves well: the judge eval checks if 12 hand-labelled articles get classified correctly (accuracy, precision, recall). Run it before and after every prompt or model change.

**Q: How do you know a prompt change made things better?** I run the eval before and after and compare the numbers, instead of eyeballing one output.

---

## 60-second pitch
"I built a daily content agent in Python with LangGraph. It pulls ~100 AI articles from five feeds, dedupes them against SQLite memory, and uses a cheap heuristic to shortlist 12 before any LLM call. A Gemini judge scores those on a rubric as validated JSON, but code applies the weights and a quality bar, so it can say 'nothing good today'. The winner goes to a tool-using research agent with step budgets and per-tool limits, then a writer. Citations are checked against URLs the tools actually returned. Drafts are emailed for human approval; failures trigger alerts. It's provider-agnostic, has 36 offline tests plus an eval harness, and runs as a FastAPI service in Docker."
