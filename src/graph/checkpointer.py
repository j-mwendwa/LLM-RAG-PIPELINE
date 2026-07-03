"""Persistence + invocation helpers for the LangGraph app."""
from __future__ import annotations

import uuid
from typing import Any

from src.config import cfg
from src.memory.entity_memory import EntityMemory


def new_thread_id() -> str:
    """Generate a unique thread ID for a new conversation."""
    return str(uuid.uuid4())


async def run_turn(app: Any, task: str, thread_id: str | None = None) -> dict:
    """
    Run one conversational turn through the graph.

    Loads per-thread entity memory, invokes the graph with checkpoint config, and
    returns the answer, sources, and thread id. Async because the graph's tool
    node awaits (async-only) MCP tools.
    """
    from langchain_core.messages import HumanMessage

    tid = thread_id or new_thread_id()
    memory = EntityMemory(tid)

    initial_state = {
        "messages": [HumanMessage(content=task)],
        "task": task,
        "entity_memory": memory.all(),
        "conversation_summary": None,
        "sources": [],
        "final_answer": None,
        "iteration": 0,
        "max_iterations": cfg.get("graph", {}).get("max_iterations", 8),
    }
    config = {"configurable": {"thread_id": tid}}
    result = await app.ainvoke(initial_state, config=config)

    return {
        "answer": result.get("final_answer") or "",
        "sources": result.get("sources", []),
        "thread_id": tid,
        "guardrail_triggered": result.get("guardrail_triggered", False),
    }
