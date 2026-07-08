"""
LangGraph graph assembly.

Tool-calling agent loop:
    agent ──(tool_calls?)──▶ tools ──▶ agent ──▶ … ──▶ END

Import `get_app()` to build a compiled graph with SQLite persistence.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import structlog
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph

from src.config import cfg
from src.graph.edges import route_after_input_check, should_continue
from src.graph.guardrails import input_guard_node, output_guard_node
from src.graph.nodes import agent_node, rejection_node, tool_node
from src.graph.state import AgentState

logger = structlog.get_logger()


def build_graph(checkpointer: SqliteSaver | None = None):  # noqa: ANN201
    """Assemble the tool-calling agent workflow."""
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("input_guardrail", input_guard_node)
    workflow.add_node("output_guardrail", output_guard_node)
    workflow.add_node("rejection", rejection_node)
    workflow.add_conditional_edges(
        "input_guardrail",
        route_after_input_check,
        {"rejection_node": "rejection", "agent_node": "agent"},
    )

    workflow.set_entry_point("input_guardrail")
    workflow.add_conditional_edges(
        "agent", should_continue, {"tools": "tools", "output_guardrail": "output_guardrail"}
    )
    workflow.add_edge("tools", "agent")
    workflow.add_edge("rejection", END)
    workflow.add_edge("output_guardrail", END)

    interrupt = ["tools"] if cfg.get("graph", {}).get("human_in_the_loop", False) else None
    logger.info("graph_built", human_in_the_loop=bool(interrupt))
    return workflow.compile(checkpointer=checkpointer, interrupt_before=interrupt)


def get_app(persist: bool | None = None):  # noqa: ANN201
    """
    Get a compiled app with a **sync** SQLite checkpointer.

    Note: the async serving path (`ainvoke`/`astream`) requires an async-capable
    checkpointer — use :func:`get_app_async` there. This sync variant is kept for
    tests and any synchronous callers.
    """
    persist = (
        persist if persist is not None else cfg.get("graph", {}).get("persist_checkpoints", True)
    )
    if persist:
        db_path = cfg.get("graph", {}).get("checkpoint_db", "data/checkpoints.db")
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        return build_graph(checkpointer=SqliteSaver(conn))
    return build_graph(checkpointer=None)


# Lazily-built singleton for the async serving path. Compiled on first use inside
# a running event loop because AsyncSqliteSaver requires one at construction.
_async_app = None
_async_lock = asyncio.Lock()


async def get_app_async(persist: bool | None = None):  # noqa: ANN201
    """
    Get the compiled app wired to an **async** SQLite checkpointer.

    LangGraph's `ainvoke`/`astream` call the checkpointer's async methods, which
    the sync ``SqliteSaver`` does not implement — so the FastAPI (async) path must
    use ``AsyncSqliteSaver``. The app is compiled once and cached; concurrent first
    requests are serialised by a lock so only one connection is opened.
    """
    global _async_app
    if _async_app is not None:
        return _async_app

    async with _async_lock:
        if _async_app is not None:
            return _async_app

        persist = (
            persist
            if persist is not None
            else cfg.get("graph", {}).get("persist_checkpoints", True)
        )
        if persist:
            import aiosqlite
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

            db_path = cfg.get("graph", {}).get("checkpoint_db", "data/checkpoints.db")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(db_path)
            saver = AsyncSqliteSaver(conn)
            await saver.setup()
            _async_app = build_graph(checkpointer=saver)
        else:
            _async_app = build_graph(checkpointer=None)

    logger.info("async_app_compiled", persist=bool(persist))
    return _async_app
