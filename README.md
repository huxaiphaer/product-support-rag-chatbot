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
question  ->  embed + BM25 (hybrid retrieve)  ->  rerank  ->  LLM answer (grounded)
```

## Stack

| Concern            | Choice                                                        |
| ------------------ | ------------------------------------------------------------- |
| Orchestration      | **LangGraph** (retrieve -> generate graph)                    |
| Agent scaffold     | **managed-deepagents (`mda`)** — `instructions.md` + `skills/`|
| Vector database    | **PostgreSQL + pgvector** (via `langchain-postgres` PGVector) |
| Embeddings         | Multilingual (EN/DE) embedding model                          |
| Retrieval          | Hybrid: vector + BM25, optional cross-encoder rerank          |
| LLM                | via **OpenRouter** (model tiering for price/latency)          |
| Tracing / deploy   | **LangSmith** (tracing + evals; `mda deploy`)                 |
| Tests              | `pytest` over `examples.md` + retrieval unit tests            |

`chatbot.py::answer()` invokes the compiled LangGraph graph **in-process** (this
is the graded entrypoint). `agent.py` exposes the same graph for `mda dev` /
`mda deploy` to LangSmith — deployment is for demonstration, not required to run
the bot.

## Layout (planned)

```
chatbot.py          # answer() -> graph.invoke  (graded entrypoint)
agent.py            # same graph exposed for mda dev / deploy
instructions.md     # grounding + language rules (system prompt)
skills/             # retrieval skill(s)
rag/
  ingest.py         # crawl + chunk + embed -> pgvector (offline)
  retrieve.py       # hybrid retrieval
tests/              # examples.md eval + retrieval unit tests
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

## Status

Scaffolding stage — architecture agreed, Docker + pgvector set up,
implementation of ingestion / retrieval / `answer()` in progress.
