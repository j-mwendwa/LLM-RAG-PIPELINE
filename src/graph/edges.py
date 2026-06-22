"""Conditional edge functions — control graph flow."""
from __future__ import annotations

from langchain_core.messages import AIMessage

from src.graph.state import AgentState


def should_continue(state: AgentState) -> str:
    """Route after the agent node: run tools, finish, or stop on iteration cap."""
    if state.get("iteration", 0) >= state.get("max_iterations", 8):
        return "__end__"

    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "__end__"
