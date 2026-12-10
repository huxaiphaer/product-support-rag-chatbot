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

# Key facts each answer must convey. Each fact is a group of acceptable
# equivalents (case-insensitive); the fact counts as present if ANY alternative
# appears. This tolerates wording/translation differences without gaming.
KEY_FACTS = {
    1: [["timeout"], ["advanced", "erweitert", "chat >"]],
    2: [["offline", "abwesen"]],                       # Offline mode / Abwesenheitsmodus
    3: [["/um/test/", "app.lime-connect.com"]],        # the test URL / its host
    4: [["new"], ["pending"]],
    5: [["video-tutorial"]],                           # matches tutorial(s)
    6: [["16 mb"], ["100 mb"], ["5 mb"]],
    7: [["100 mb"]],
    8: [["14"]],
    9: [["no", "not ", "cannot", "kein", "nicht"]],
    10: [["no", "not ", "cannot", "impossible", "kein", "nicht"]],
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

        for group in KEY_FACTS.get(num, []):
            checks_total += 1
            if any(alt.lower() in low for alt in group):
                checks_passed += 1
            else:
                print(f"  [Q{num}] missing fact (any of): {group!r}")

        if num in GERMAN_QUESTIONS:
            lang_total += 1
            if any(h in low for h in GERMAN_HINTS):
                lang_ok += 1
            else:
                print(f"  [Q{num}] expected a German answer, got: {reply[:80]!r}")

    ratio = checks_passed / checks_total if checks_total else 0.0
    print(f"\nFact coverage: {checks_passed}/{checks_total} ({ratio:.0%}); "
          f"German answers: {lang_ok}/{lang_total}")

    # This is a smoke-level regression gate, not a correctness certificate:
    # strict substring matching under-counts correct answers (synonyms, wording,
    # provider non-determinism even at temperature 0). Typical coverage is
    # ~70-80%; 0.6 catches a real regression (e.g. a broken index or prompt)
    # while tolerating normal variance. The per-question diagnostics above show
    # exactly which facts were and weren't surfaced.
    assert ratio >= 0.6, f"fact coverage too low: {ratio:.0%}"
    # Answering in the question's language is a hard requirement.
    assert lang_ok == lang_total, "some German questions were not answered in German"
