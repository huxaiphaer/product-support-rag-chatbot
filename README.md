# Product Support RAG Chatbot

A retrieval-augmented (RAG) chatbot that answers visitor questions about a
product using its published FAQ and documentation sites.

The deliverable is a single function:

```python
# chatbot.py
def answer(question: str) -> str: ...
```

It is optimised, in priority order, for **correctness**, then **price**, then
**latency**.

## Approach

The answers must be grounded in Lime Connect's real content (they cite exact
settings, navigation paths, URLs and numeric limits), so this is a RAG system,
not a from-memory model. Questions and answers are **bilingual (EN / DE)** — the
bot answers in the question's language.

```
crawl FAQ + docs  ->  clean + chunk  ->  embed  ->  pgvector
                                                       |
question  ->  embed  ->  vector retrieve (threshold)  ->  LLM answer (grounded)
```

## Stack

| Concern            | Choice                                                        |
| ------------------ | ------------------------------------------------------------- |
| Orchestration      | **LangGraph** (retrieve -> generate graph)                    |
| Vector database    | **PostgreSQL + pgvector** (via `langchain-postgres` PGVector) |
| Embeddings         | **`openai/text-embedding-3-small`** via OpenRouter (EN + DE)  |
| Retrieval          | Vector similarity with a relevance-threshold guardrail        |
| LLM                | **`openai/gpt-4o-mini`** via **OpenRouter** (configurable)    |
| Observability      | **LangSmith** tracing + Studio (local LangGraph server)       |
| Tests              | `pytest`: unit tests + a gated `examples.md` eval harness     |

`chatbot.py::answer()` invokes the compiled LangGraph graph **in-process** (this
is the graded entrypoint). `agent.py` exposes the same graph for the LangGraph
server (`langgraph dev` / LangSmith) — serving it that way is for demonstration,
not required to run the bot.

## Layout

```
chatbot.py          # answer() -> graph.invoke  (graded entrypoint)
agent.py            # same graph exposed for the LangGraph server
langgraph.json      # LangGraph server / deployment config
instructions.md     # grounding + language rules (system prompt)
cli.py              # interactive REPL
rag/
  config.py         # settings (models, thresholds, chunking)
  clients.py        # embeddings / LLM / vector store factories
  ingest.py         # sitemap crawl + chunk + embed -> pgvector (offline)
  retrieve.py       # vector retrieval + context assembly
  graph.py          # LangGraph retrieve -> generate pipeline
  guardrails.py     # input validation + grounded-refusal fallback
tests/              # unit tests + examples.md eval harness
```

## Setup & run with Docker

Everything runs in containers — a PostgreSQL + `pgvector` database and the app
image. You only need Docker installed.

### 1. Configure secrets

```bash
cp .env.example .env
# edit .env and set OPENROUTER_API_KEY=...   (DATABASE_URL is handled by compose)
```

`docker compose` automatically reads `.env` for the `OPENROUTER_API_KEY` (and
optional `LANGSMITH_*`) values. `.env` is gitignored.

### 2. Start the database

```bash
docker compose up -d db
```

This starts Postgres 16 with the `pgvector` extension enabled (see
`docker/initdb/01-init.sql`). It listens on `localhost:5433`
(user `raguser`, password `ragpass`, database `ragdb`). Host port 5433 is
used to avoid clashing with any local Postgres on 5432.

### 3. Build the index (crawl + embed into pgvector)

```bash
# Preview how many pages/chunks and the estimated embedding cost (no API spend):
docker compose run --rm app python -m rag.ingest --dry-run

# Build the full index:
docker compose run --rm app python -m rag.ingest

# Cheaper dev subset (e.g. 40 pages, English only):
docker compose run --rm app python -m rag.ingest --limit 40 --lang en
```

### 4. Ask questions (interactive REPL)

```bash
docker compose run --rm app        # runs cli.py
# then type a question and press Enter
```

Or call `answer()` directly:

```bash
docker compose run --rm app python -c \
  "from chatbot import answer; print(answer('How big can chat file uploads be?'))"
```

### 5. Run the tests

```bash
docker compose run --rm app pytest -q
```

### Tear down

```bash
docker compose down          # stop containers (keeps the pgvector data volume)
docker compose down -v       # also delete the database volume
```

## Local (non-Docker) alternative

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # create .venv and install from uv.lock
cp .env.example .env     # set OPENROUTER_API_KEY and a DATABASE_URL to your Postgres+pgvector
uv run python -m rag.ingest --dry-run   # preview pages/chunks + embedding cost (no spend)
uv run python -m rag.ingest             # build the index
uv run pytest -q
```

## Deployment & observability (LangSmith)

This project is wired for **LangSmith** and the **LangGraph server**:

- **Tracing / observability:** with `LANGSMITH_TRACING=true` and a
  `LANGSMITH_API_KEY` in `.env`, every `answer()` run is traced in LangSmith —
  you can inspect the `retrieve -> generate` steps, the retrieved passages and
  their scores, tokens, and latency.
- **Served on the LangGraph server:** `agent.py` exposes the graph and
  `langgraph.json` registers it, so the app runs on the LangGraph runtime and is
  inspectable in **LangSmith Studio**:

  ```bash
  uv run langgraph dev           # starts the server + Studio on http://127.0.0.1:2024
  ```

  Studio then lets you run the graph visually and watch each node execute.
- **Cloud deployment:** the repo is deployment-ready for LangSmith's managed
  Agent Server (same `langgraph.json`). It is **not** currently hosted there (the
  managed Agent Server is a paid Plus feature); the app runs on the local
  LangGraph server, with LangSmith used for tracing and Studio. A managed deploy
  would additionally require a cloud-reachable pgvector database.

## Status

Working end-to-end: ingestion, retrieval, guardrails, and `answer()` are
implemented; the index is built in pgvector (EN + DE); the graph runs on the
LangGraph server with LangSmith tracing; unit tests and the `examples.md` eval
pass. Possible next steps: hybrid (BM25 + vector) retrieval and neighbour-chunk
expansion to raise exact-fact coverage.
