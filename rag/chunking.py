"""Pure helpers for language detection, chunking, and stable chunk IDs.

Kept dependency-light (only langchain-text-splitters) and free of network/DB so
they can be unit-tested cheaply.
"""
from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter


# The sites publish these language prefixes; English lives at the root (no
# prefix). Anything else as a first path segment is page content, not a language.
LANGUAGE_PREFIXES = {"de", "fr", "es", "it", "nl", "pt", "en"}


def lang_from_url(url: str) -> str:
    """Return the language code from the first path segment, defaulting to 'en'.

    e.g. /de/... -> 'de', /fr/... -> 'fr', /features/... -> 'en' (root English).
    """
    path = url.split("://", 1)[-1]
    path = path[path.find("/"):] if "/" in path else "/"
    first = path.strip("/").split("/", 1)[0] if path.strip("/") else ""
    return first if first in LANGUAGE_PREFIXES else "en"


def chunk_id(url: str, index: int) -> str:
    """Deterministic ID so re-ingesting upserts instead of duplicating rows."""
    digest = hashlib.sha1(f"{url}#{index}".encode("utf-8")).hexdigest()
    return digest


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [c.strip() for c in splitter.split_text(text) if c.strip()]
