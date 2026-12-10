"""The LangGraph retrieve -> generate pipeline.

State flows: question -> (retrieve) docs -> (generate) answer.

Guardrails applied here:
  * If no passage clears the relevance threshold, return the safe NO_ANSWER
    fallback WITHOUT calling the LLM (prevents hallucination and saves cost).
  * The system prompt (instructions.md) enforces grounding, language matching,
    and prompt-injection resistance.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from rag.clients import get_llm
from rag.config import get_settings
from rag.guardrails import NO_ANSWER
from rag.retrieve import Passage, build_context, retrieve

logger = logging.getLogger(__name__)

_INSTRUCTIONS_PATH = Path(__file__).resolve().parent.parent / "instructions.md"


@lru_cache(maxsize=1)
def _instructions() -> str:
    return _INSTRUCTIONS_PATH.read_text(encoding="utf-8")


class State(TypedDict, total=False):
    question: str
    passages: list[Passage]
    answer: str


def _retrieve_node(state: State) -> State:
    return {"passages": retrieve(state["question"])}


def _generate_node(state: State) -> State:
    passages = state.get("passages") or []
    if not passages:
        # Grounding guardrail: refuse rather than fabricate. No LLM call.
        logger.info("no grounded passages; returning safe fallback without calling the LLM")
        return {"answer": NO_ANSWER}

    s = get_settings()
    context = build_context(passages, s.max_context_chars)
    messages = [
        SystemMessage(content=_instructions()),
        HumanMessage(content=f"<context>\n{context}\n</context>\n\nQuestion: {state['question']}"),
    ]
    reply = get_llm().invoke(messages)
    return {"answer": reply.content.strip()}


@lru_cache(maxsize=1)
def build_graph():
    """Compile and cache the graph (built once per process)."""
    g = StateGraph(State)
    g.add_node("retrieve", _retrieve_node)
    g.add_node("generate", _generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()
