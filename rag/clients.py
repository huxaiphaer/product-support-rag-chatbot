"""Factory functions for the embedding model, the LLM, and the vector store.

All three talk to OpenRouter (embeddings + chat) or PostgreSQL (pgvector) using
settings from :mod:`rag.config`. Kept in one place so the ingestion pipeline and
the query-time graph share identical configuration.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from rag.config import Settings, get_settings

_ATTRIBUTION_HEADERS = {
    # Optional OpenRouter attribution headers (public repo, no private data).
    "HTTP-Referer": "https://github.com/huxaiphaer/product-support-rag-chatbot",
    "X-Title": "product-support-rag-chatbot",
}


def _require_key(settings: Settings) -> None:
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to .env before embedding or answering."
        )


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    s = get_settings()
    _require_key(s)
    return OpenAIEmbeddings(
        model=s.embed_model,
        base_url=s.openrouter_base_url,
        api_key=s.openrouter_api_key,
        # Send raw strings (not pre-tokenised arrays) to the OpenRouter endpoint.
        check_embedding_ctx_length=False,
        default_headers=_ATTRIBUTION_HEADERS,
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    s = get_settings()
    _require_key(s)
    return ChatOpenAI(
        model=s.gen_model,
        base_url=s.openrouter_base_url,
        api_key=s.openrouter_api_key,
        temperature=s.temperature,
        max_tokens=s.max_output_tokens,
        timeout=60,
        default_headers=_ATTRIBUTION_HEADERS,
    )


def get_vectorstore(embeddings: OpenAIEmbeddings | None = None):
    """Return a PGVector store bound to the configured collection.

    Imported lazily so that unit tests not touching the DB don't require the
    Postgres driver to be importable.
    """
    from langchain_postgres import PGVector

    s = get_settings()
    return PGVector(
        embeddings=embeddings or get_embeddings(),
        collection_name=s.collection,
        connection=s.database_url,
        use_jsonb=True,
    )
