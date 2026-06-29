"""Conditional edge functions — control graph flow."""
from __future__ import annotations

from langchain_core.messages import AIMessage

from src.graph.state import AgentState


def after_input_guard(state: AgentState) -> str:
    """
    Route after the input guardrail node.

    • Blocked request  → ``"__end__"``  (skip the agent entirely)
    • Clean request    → ``"agent"``
    """
    if state.get("guardrail_triggered"):
        return "__end__"
    return "agent"


def should_continue(state: AgentState) -> str:
    """
    Route after the agent node.

    • Iteration cap hit        → ``"output_guard"``
    • Agent wants to use tools → ``"tools"``
    • Agent has a final answer → ``"output_guard"``
    """
    if state.get("iteration", 0) >= state.get("max_iterations", 8):
        return "output_guard"

    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "output_guard"
