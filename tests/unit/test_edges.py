"""
Unit tests for graph routing (src/graph/edges.py).

Tests cover:
  - route_after_input_check: reject → rejection_node, allow → agent_node
  - should_continue: tool calls → tools, no tool calls → output_guardrail,
                     iteration cap → output_guardrail
"""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from src.graph.edges import route_after_input_check, should_continue


def _state(
    messages: list,
    iteration: int = 0,
    max_iterations: int = 8,
    input_security: dict | None = None,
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
        "input_security": input_security,
    }


# ── route_after_input_check ───────────────────────────────────────────────────


class TestRouteAfterInputCheck:
    def test_rejected_routes_to_rejection_node(self) -> None:
        state = _state(
            messages=[HumanMessage(content="bad")],
            input_security={"decision": "reject", "reason": "Blocked phrase"},
        )
        assert route_after_input_check(state) == "rejection_node"

    def test_allowed_routes_to_agent_node(self) -> None:
        state = _state(
            messages=[HumanMessage(content="What is RAG?")],
            input_security={"decision": "allow", "reason": ""},
        )
        assert route_after_input_check(state) == "agent_node"

    def test_none_security_defaults_to_agent_node(self) -> None:
        state = _state(messages=[HumanMessage(content="hi")])
        # input_security defaults to None → should route to agent_node
        assert route_after_input_check(state) == "agent_node"

    def test_empty_dict_security_routes_to_agent_node(self) -> None:
        state = _state(
            messages=[HumanMessage(content="hi")],
            input_security={},
        )
        assert route_after_input_check(state) == "agent_node"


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

    def test_no_tool_calls_routes_to_output_guardrail(self) -> None:
        state = _state(messages=[self._ai_no_tools()], iteration=1)
        assert should_continue(state) == "output_guardrail"

    def test_iteration_cap_routes_to_output_guardrail(self) -> None:
        # Even if there are tool calls, iteration cap takes priority
        state = _state(
            messages=[self._ai_with_tools()],
            iteration=8,
            max_iterations=8,
        )
        assert should_continue(state) == "output_guardrail"

    def test_iteration_below_cap_allows_tools(self) -> None:
        state = _state(messages=[self._ai_with_tools()], iteration=7, max_iterations=8)
        assert should_continue(state) == "tools"

    def test_custom_max_iterations(self) -> None:
        state = _state(messages=[self._ai_with_tools()], iteration=3, max_iterations=3)
        assert should_continue(state) == "output_guardrail"
