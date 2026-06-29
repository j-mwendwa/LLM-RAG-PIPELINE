"""
Unit tests for graph routing (src/graph/edges.py).

Tests cover:
  - after_input_guard: blocked → __end__, clean → agent
  - should_continue: tool calls → tools, no tool calls → output_guard,
                     iteration cap → output_guard
"""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.graph.edges import after_input_guard, should_continue


def _state(
    messages: list,
    iteration: int = 0,
    max_iterations: int = 8,
    guardrail_triggered: bool = False,
    final_answer: str | None = None,
) -> dict:
    return {
        "messages": messages,
        "task": "test",
        "entity_memory": {},
        "conversation_summary": None,
        "sources": [],
        "final_answer": final_answer,
        "iteration": iteration,
        "max_iterations": max_iterations,
        "guardrail_triggered": guardrail_triggered,
    }


# ── after_input_guard ──────────────────────────────────────────────────────────


class TestAfterInputGuard:
    def test_blocked_routes_to_end(self) -> None:
        state = _state(
            messages=[HumanMessage(content="bad")],
            guardrail_triggered=True,
        )
        assert after_input_guard(state) == "__end__"

    def test_clean_routes_to_agent(self) -> None:
        state = _state(
            messages=[HumanMessage(content="What is RAG?")],
            guardrail_triggered=False,
        )
        assert after_input_guard(state) == "agent"

    def test_missing_guardrail_field_defaults_to_agent(self) -> None:
        state = _state(messages=[HumanMessage(content="hi")])
        # guardrail_triggered defaults to False → should route to agent
        assert after_input_guard(state) == "agent"


# ── should_continue ────────────────────────────────────────────────────────────


class TestShouldContinue:
    def _ai_with_tools(self) -> AIMessage:
        msg = AIMessage(content="")
        msg.tool_calls = [{"name": "knowledge_base_search", "args": {"question": "RAG"}, "id": "1"}]
        return msg

    def _ai_no_tools(self) -> AIMessage:
        msg = AIMessage(content="The answer is 42.")
        msg.tool_calls = []
        return msg

    def test_tool_calls_routes_to_tools(self) -> None:
        state = _state(messages=[self._ai_with_tools()], iteration=1)
        assert should_continue(state) == "tools"

    def test_no_tool_calls_routes_to_output_guard(self) -> None:
        state = _state(messages=[self._ai_no_tools()], iteration=1)
        assert should_continue(state) == "output_guard"

    def test_iteration_cap_routes_to_output_guard(self) -> None:
        # Even if there are tool calls, iteration cap takes priority
        state = _state(
            messages=[self._ai_with_tools()],
            iteration=8,
            max_iterations=8,
        )
        assert should_continue(state) == "output_guard"

    def test_iteration_below_cap_allows_tools(self) -> None:
        state = _state(messages=[self._ai_with_tools()], iteration=7, max_iterations=8)
        assert should_continue(state) == "tools"

    def test_custom_max_iterations(self) -> None:
        state = _state(messages=[self._ai_with_tools()], iteration=3, max_iterations=3)
        assert should_continue(state) == "output_guard"
