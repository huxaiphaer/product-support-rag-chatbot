"""Query-time retrieval from pgvector with a relevance-threshold guardrail."""
from __future__ import annotations

import logging
from dataclasses import dataclass

from rag.clients import get_vectorstore
from rag.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class Passage:
    text: str
    source: str
    title: str
    lang: str
    score: float


def retrieve(question: str) -> list[Passage]:
    """Return relevant passages, best first, filtered by the relevance threshold.

    An empty list means nothing cleared the bar — the caller must then refuse to
    answer rather than hallucinate (see rag.graph).
    """
    s = get_settings()
    store = get_vectorstore()
    # Over-fetch a little, then keep only what clears the threshold.
    results = store.similarity_search_with_relevance_scores(question, k=s.top_k)
    logger.debug("retrieved %d candidates (threshold=%.2f)", len(results), s.relevance_threshold)

    passages: list[Passage] = []
    for doc, score in results:
        if score is not None and score < s.relevance_threshold:
            continue
        md = doc.metadata or {}
        passages.append(
            Passage(
                text=doc.page_content,
                source=md.get("source", ""),
                title=md.get("title", ""),
                lang=md.get("lang", ""),
                score=float(score) if score is not None else 0.0,
            )
        )
    logger.debug("%d passages cleared the relevance threshold", len(passages))
    return passages


def build_context(passages: list[Passage], max_chars: int) -> str:
    """Join passages into a single, size-capped context block for the LLM."""
    blocks, used = [], 0
    for p in passages:
        header = f"[source: {p.source}]"
        block = f"{header}\n{p.text}"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks)
