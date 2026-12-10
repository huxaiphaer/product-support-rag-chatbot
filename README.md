# Lime Connect Product Chatbot

A retrieval-augmented (RAG) chatbot that answers visitor questions about
**Lime Connect** using its published FAQ (`faq.lime-connect.com`) and
documentation (`docs.lime-connect.com`).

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

## Setup (planned)

```bash
uv sync
cp .env.example .env     # add OPENROUTER_API_KEY, DATABASE_URL (pgvector)
# bring up Postgres+pgvector, then build the index:
python -m rag.ingest
pytest
```

## Status

Scaffolding stage — architecture agreed, implementation in progress.
