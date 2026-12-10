"""Pure helpers for language detection, chunking, and stable chunk IDs.

Kept dependency-light (only langchain-text-splitters) and free of network/DB so
they can be unit-tested cheaply.
"""
from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter


def lang_from_url(url: str) -> str:
    """English lives at the root; German is mirrored under /de/."""
    path = url.split("://", 1)[-1]
    path = path[path.find("/"):] if "/" in path else "/"
    return "de" if path.startswith("/de/") or path.rstrip("/").endswith("/de") else "en"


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
