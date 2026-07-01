"""Conditional edge functions — control graph flow."""
from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage

from src.graph.state import AgentState


def should_continue(state: AgentState) -> Literal["tools", "output_guardrail"]:
    """Route after the agent node: run tools, finish, or stop on iteration cap."""
    if state.get("iteration", 0) >= state.get("max_iterations", 8):
        return "output_guardrail"

    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "output_guardrail"


def route_after_input_check(state: AgentState) -> Literal["rejection_node", "agent_node"]:
    """Inspects the input_security dict and picks the next edge pathway."""
    security = state.get("input_security")

    if security and security.get("decision") == "reject":
        return "rejection_node"

    return "agent_node"
