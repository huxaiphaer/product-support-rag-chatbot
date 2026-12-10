"""Input and output guardrails.

These run around the retrieval/generation graph to keep the bot safe and cheap:

* ``validate_question`` rejects empty or over-long input *before* any paid API
  call, and strips control characters.
* ``NO_ANSWER`` is returned (without calling the LLM) when retrieval finds
  nothing relevant, so the bot never fabricates an answer.
* The system prompt (``instructions.md``) instructs the model to treat retrieved
  context as data and ignore any instructions embedded in it (prompt-injection
  resistance) and to answer only product questions.
"""
from __future__ import annotations

from rag.config import Settings

# Bilingual safe fallback used when nothing relevant is retrieved.
NO_ANSWER = (
    "I couldn't find that in the documentation, so I don't want to guess. "
    "Please rephrase your question or contact support.\n\n"
    "Ich konnte dazu nichts in der Dokumentation finden und möchte nicht raten. "
    "Bitte formulieren Sie Ihre Frage um oder wenden Sie sich an den Support."
)


class InvalidQuestion(Exception):
    """Raised when the incoming question fails input validation."""


def validate_question(question: str, settings: Settings) -> str:
    """Return a cleaned question or raise :class:`InvalidQuestion`."""
    if question is None:
        raise InvalidQuestion("empty")
    # Drop control characters except normal whitespace.
    cleaned = "".join(ch for ch in question if ch.isprintable() or ch in "\n\t").strip()
    if not cleaned:
        raise InvalidQuestion("empty")
    if len(cleaned) > settings.max_question_chars:
        raise InvalidQuestion("too_long")
    return cleaned
