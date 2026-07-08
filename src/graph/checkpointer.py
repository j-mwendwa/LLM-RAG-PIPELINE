"""Persistence + invocation helpers for the LangGraph app."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any

from src.config import cfg
from src.graph.nodes import content_to_text
from src.memory.entity_memory import EntityMemory


def new_thread_id() -> str:
    """Generate a unique thread ID for a new conversation."""
    return str(uuid.uuid4())


async def run_turn(  # noqa: ANN401
    app: Any, task: str, thread_id: str | None = None
) -> dict[str, Any]:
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


async def run_turn_stream(  # noqa: ANN401
    app: Any, task: str, thread_id: str | None = None
) -> AsyncIterator[dict[str, Any]]:
    """
    Run one conversational turn, streaming the agent's answer token-by-token.

    Async generator yielding dict events:
      - {"type": "token", "data": <text chunk>} for each natural-language token.
      - {"type": "done",  "data": {answer, sources, thread_id, guardrail_triggered}}
        once, at the end.

    Only prose tokens from the ``agent`` node are streamed; tool-deciding passes
    emit empty-content chunks, so this naturally streams just the final answer.
    Guardrail rejections produce no tokens — the caller should fall back to the
    ``answer`` in the terminal ``done`` event.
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

    final_state: dict[str, Any] | None = None
    async for mode, chunk in app.astream(
        initial_state, config=config, stream_mode=["messages", "values"]
    ):
        if mode == "messages":
            msg, meta = chunk
            if meta.get("langgraph_node") == "agent":
                # Gemini chunks may carry str or list-of-parts content; flatten to
                # text. Tool-deciding passes flatten to "" and are skipped.
                text = content_to_text(getattr(msg, "content", ""))
                if text:
                    yield {"type": "token", "data": text}
        elif mode == "values":
            final_state = chunk

    final_state = final_state or {}
    yield {
        "type": "done",
        "data": {
            "answer": final_state.get("final_answer") or "",
            "sources": final_state.get("sources", []),
            "thread_id": tid,
            "guardrail_triggered": final_state.get("guardrail_triggered", False),
        },
    }
