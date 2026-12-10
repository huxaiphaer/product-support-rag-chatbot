"""Central configuration, loaded from environment (.env supported).

Every knob that affects cost or behaviour is here and overridable via env vars,
so the chatbot can be tuned without code changes.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# Sites to index. English lives at the root; German is mirrored under /de/.
SITEMAPS = {
    "faq": "https://faq.lime-connect.com/sitemap.xml",
    "docs": "https://docs.lime-connect.com/sitemap.xml",
}


@dataclass(frozen=True)
class Settings:
    # OpenRouter (single provider for embeddings + generation)
    openrouter_api_key: str
    openrouter_base_url: str
    embed_model: str
    gen_model: str

    # PostgreSQL + pgvector
    database_url: str
    collection: str

    # Retrieval
    top_k: int
    relevance_threshold: float  # drop chunks below this cosine relevance [0..1]
    max_context_chars: int      # cap context sent to the LLM (cost control)

    # Generation
    temperature: float
    max_output_tokens: int      # cap output (cost control)

    # Guardrails
    max_question_chars: int

    # Chunking
    chunk_size: int
    chunk_overlap: int


def _get_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
        openrouter_base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        embed_model=os.environ.get("EMBED_MODEL", "openai/text-embedding-3-small"),
        gen_model=os.environ.get("GEN_MODEL", "openai/gpt-4o-mini"),
        database_url=os.environ.get(
            "DATABASE_URL", "postgresql+psycopg://raguser:ragpass@localhost:5432/ragdb"
        ),
        collection=os.environ.get("PGVECTOR_COLLECTION", "lime_docs"),
        top_k=int(os.environ.get("TOP_K", "5")),
        relevance_threshold=float(os.environ.get("RELEVANCE_THRESHOLD", "0.18")),
        max_context_chars=int(os.environ.get("MAX_CONTEXT_CHARS", "8000")),
        temperature=float(os.environ.get("TEMPERATURE", "0")),
        max_output_tokens=int(os.environ.get("MAX_OUTPUT_TOKENS", "600")),
        max_question_chars=int(os.environ.get("MAX_QUESTION_CHARS", "1000")),
        chunk_size=int(os.environ.get("CHUNK_SIZE", "1200")),
        # Generous overlap keeps a lead-in sentence together with the URL/value
        # it introduces, so facts aren't split across chunk boundaries.
        chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", "300")),
    )
