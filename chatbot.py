"""Graded entrypoint.

`answer(question)` runs the LangGraph retrieve->generate pipeline in-process.
Input is validated first (guardrail), and identical questions are cached within
the process so they aren't paid for twice.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from rag.config import get_settings
from rag.graph import build_graph
from rag.guardrails import NO_ANSWER, InvalidQuestion, validate_question

logger = logging.getLogger(__name__)


@lru_cache(maxsize=256)
def answer(question: str) -> str:
    settings = get_settings()
    try:
        cleaned = validate_question(question, settings)
    except InvalidQuestion as exc:
        if str(exc) == "too_long":
            return "Your question is too long. Please shorten it and try again."
        return "Please ask a question about the product."

    try:
        result = build_graph().invoke({"question": cleaned})
        return result["answer"]
    except Exception:  # never surface a stack trace to the visitor
        logger.exception("answer() failed for question: %s", cleaned[:120])
        return NO_ANSWER
