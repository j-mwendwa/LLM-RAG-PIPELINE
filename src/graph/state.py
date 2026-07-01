"""
LangGraph state definition.
State is a TypedDict that flows through every node and is persisted by the
checkpointer between turns.
"""
from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Main workflow state — passed to every node."""

    # Conversation messages — appended via the add_messages reducer.
    messages: Annotated[list[BaseMessage], add_messages]

    # The current user request.
    task: str

    # Context-engineering inputs injected at assembly time.
    entity_memory: dict[str, str]
    conversation_summary: str | None

    # Citations gathered from tool calls this turn.
    sources: list[str]

    #Security decision from the guardrail node.
    input_security: dict | None

    # Output + control.
    final_answer: str | None
    iteration: int
    max_iterations: int
