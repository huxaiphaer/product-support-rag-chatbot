"""Fast, free unit tests (no network, no DB, no API)."""
from __future__ import annotations

import pytest

from rag.chunking import chunk_id, lang_from_url, split_text
from rag.config import get_settings
from rag.guardrails import InvalidQuestion, validate_question


def test_lang_from_url():
    # Root paths are English.
    assert lang_from_url("https://docs.lime-connect.com/features/channels") == "en"
    assert lang_from_url("https://docs.lime-connect.com") == "en"
    # Known language prefixes are detected, not mislabelled as English.
    assert lang_from_url("https://docs.lime-connect.com/de/features/channels") == "de"
    assert lang_from_url("https://docs.lime-connect.com/fr/configuration/team") == "fr"
    assert lang_from_url("https://docs.lime-connect.com/es/setup") == "es"
    assert lang_from_url("https://faq.lime-connect.com/de") == "de"


def test_chunk_id_is_deterministic_and_unique():
    url = "https://docs.lime-connect.com/x"
    assert chunk_id(url, 0) == chunk_id(url, 0)
    assert chunk_id(url, 0) != chunk_id(url, 1)
    assert chunk_id(url, 0) != chunk_id("https://docs.lime-connect.com/y", 0)


def test_split_text_respects_size_and_drops_empties():
    text = ("Sentence number %d. " % 0) + " ".join(f"word{i}" for i in range(500))
    chunks = split_text(text, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)
    assert all(len(c) <= 260 for c in chunks)  # size + separator slack


def test_validate_question_cleans_and_accepts():
    s = get_settings()
    assert validate_question("  How big can uploads be?  ", s) == "How big can uploads be?"


def test_validate_question_rejects_empty():
    s = get_settings()
    with pytest.raises(InvalidQuestion):
        validate_question("   ", s)


def test_validate_question_rejects_too_long():
    s = get_settings()
    with pytest.raises(InvalidQuestion):
        validate_question("x" * (s.max_question_chars + 1), s)
