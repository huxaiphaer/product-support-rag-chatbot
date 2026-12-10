"""Deployment entrypoint.

Exposes the same compiled LangGraph pipeline used by `chatbot.answer()` so it
can be served locally (`langgraph dev`) or deployed to LangSmith Deployment
(formerly LangGraph Platform) via `langgraph.json`.

The graded task uses `chatbot.answer()`; this module is for the hosted showcase.
"""
from __future__ import annotations

from rag.graph import build_graph

# LangGraph deployment looks for a module-level graph object.
graph = build_graph()
