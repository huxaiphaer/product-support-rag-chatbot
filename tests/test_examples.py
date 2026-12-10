"""Evaluation harness over examples.md.

This is an INTEGRATION test: it crawls nothing but it does call the LLM and the
pgvector index, so it costs money. It is skipped unless you opt in:

    RUN_EVAL=1 OPENROUTER_API_KEY=... uv run pytest tests/test_examples.py -s

It reads the questions from examples.md, asks the bot, and checks that each
answer contains the key facts and is in the question's language. It asserts an
overall pass ratio rather than every single fact, to tolerate harmless wording
differences.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()  # so the gate below sees OPENROUTER_API_KEY from .env

RUN_EVAL = os.environ.get("RUN_EVAL") == "1" and bool(os.environ.get("OPENROUTER_API_KEY"))
pytestmark = pytest.mark.skipif(not RUN_EVAL, reason="set RUN_EVAL=1 and OPENROUTER_API_KEY to run")

EXAMPLES = Path(__file__).resolve().parent.parent / "examples.md"

# Key facts each answer must mention (case-insensitive substrings), in file order.
KEY_FACTS = {
    1: ["timeout", "advanced"],
    2: ["offline"],
    3: ["/um/test/"],
    4: ["new", "pending"],
    5: ["video-tutorials"],
    6: ["16 mb", "100 mb", "5 mb"],
    7: ["100 mb"],
    8: ["14"],
    9: ["no"],
    10: ["no"],
}
GERMAN_QUESTIONS = {2, 5, 6}
GERMAN_HINTS = ("sie", " der ", " die ", " und ", " im ", "ä", "ö", "ü", "ß")


def _parse_examples() -> list[tuple[int, str]]:
    text = EXAMPLES.read_text(encoding="utf-8")
    pairs = []
    for m in re.finditer(r"^##\s*(\d+)\.\s*(.+)$", text, flags=re.MULTILINE):
        pairs.append((int(m.group(1)), m.group(2).strip()))
    return pairs


def test_examples_eval():
    from chatbot import answer

    questions = _parse_examples()
    assert questions, "could not parse examples.md"

    checks_total = 0
    checks_passed = 0
    lang_ok = 0
    lang_total = 0

    for num, question in questions:
        reply = answer(question)
        assert reply and reply.strip(), f"empty answer for Q{num}"
        low = reply.lower()

        for fact in KEY_FACTS.get(num, []):
            checks_total += 1
            if fact.lower() in low:
                checks_passed += 1
            else:
                print(f"  [Q{num}] missing fact: {fact!r}")

        if num in GERMAN_QUESTIONS:
            lang_total += 1
            if any(h in low for h in GERMAN_HINTS):
                lang_ok += 1
            else:
                print(f"  [Q{num}] expected a German answer, got: {reply[:80]!r}")

    ratio = checks_passed / checks_total if checks_total else 0.0
    print(f"\nFact coverage: {checks_passed}/{checks_total} ({ratio:.0%}); "
          f"German answers: {lang_ok}/{lang_total}")

    assert ratio >= 0.7, f"fact coverage too low: {ratio:.0%}"
    assert lang_ok == lang_total, "some German questions were not answered in German"
