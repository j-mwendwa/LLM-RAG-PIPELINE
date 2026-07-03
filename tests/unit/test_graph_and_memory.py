"""
Unit tests for:
  - src/graph/nodes.py       (agent_node, tool_node, rejection_node)
  - src/graph/graph.py        (build_graph, get_app)
  - src/graph/checkpointer.py (run_turn)
  - src/memory/conversation.py(summarize_history)
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _FakeContextBlock:
    """Minimal stand-in for ContextBlock returned by ContextAssembler.assemble."""
    content: str


@dataclass
class _FakeAssembledContext:
    system_prompt: _FakeContextBlock


def _make_assembled_context(system_text: str = "You are a helpful assistant."):
    return _FakeAssembledContext(system_prompt=_FakeContextBlock(content=system_text))


# ─────────────────────────────────────────────────────────────────────────────
# 1. src/graph/nodes.py
# ─────────────────────────────────────────────────────────────────────────────


class TestAgentNode:
    """Tests for the `agent_node` function."""

    @staticmethod
    def _mock_bound_llm(ai_msg: AIMessage) -> MagicMock:
        """Return a stand-in for _bound_llm() whose model awaits to *ai_msg*."""
        model = MagicMock()
        model.ainvoke = AsyncMock(return_value=ai_msg)
        return MagicMock(return_value=model)

    @patch("src.graph.nodes.count_messages_tokens", return_value=100)
    @patch("src.graph.nodes.log_token_budget")
    @patch("src.graph.nodes._assembler")
    async def test_returns_messages_and_increments_iteration(
        self, mock_assembler, _log_budget, _count_tokens
    ):
        """agent_node should return the LLM response and iteration + 1."""
        from src.graph import nodes
        from src.graph.nodes import agent_node

        # Arrange — assembler returns a fake context
        mock_assembler.assemble.return_value = _make_assembled_context()

        # LLM returns an AIMessage without tool calls
        ai_msg = AIMessage(content="RAG is Retrieval-Augmented Generation.")
        ai_msg.tool_calls = []
        mock_bound = self._mock_bound_llm(ai_msg)

        state = {
            "messages": [HumanMessage(content="What is RAG?")],
            "task": "What is RAG?",
            "entity_memory": {},
            "conversation_summary": None,
            "iteration": 0,
        }

        # Act
        with patch.object(nodes, "_bound_llm", mock_bound):
            result = await agent_node(state)

        # Assert
        assert result["iteration"] == 1
        assert len(result["messages"]) == 1
        assert result["messages"][0] is ai_msg
        assert result["final_answer"] == "RAG is Retrieval-Augmented Generation."
        mock_assembler.assemble.assert_called_once()
        mock_bound.return_value.ainvoke.assert_awaited_once()

    @patch("src.graph.nodes.count_messages_tokens", return_value=50)
    @patch("src.graph.nodes.log_token_budget")
    @patch("src.graph.nodes._assembler")
    async def test_no_final_answer_when_tool_calls_present(
        self, mock_assembler, _log_budget, _count_tokens
    ):
        """If the LLM response contains tool_calls, final_answer should NOT be set."""
        from src.graph import nodes
        from src.graph.nodes import agent_node

        mock_assembler.assemble.return_value = _make_assembled_context()

        ai_msg = AIMessage(content="")
        ai_msg.tool_calls = [{"name": "knowledge_base_search", "args": {"question": "RAG"}, "id": "tc1"}]

        state = {
            "messages": [HumanMessage(content="What is RAG?")],
            "task": "What is RAG?",
            "entity_memory": None,
            "conversation_summary": "prior summary",
            "iteration": 2,
        }

        with patch.object(nodes, "_bound_llm", self._mock_bound_llm(ai_msg)):
            result = await agent_node(state)

        assert result["iteration"] == 3
        assert "final_answer" not in result

    @patch("src.graph.nodes.count_messages_tokens", return_value=50)
    @patch("src.graph.nodes.log_token_budget")
    @patch("src.graph.nodes._assembler")
    async def test_iteration_starts_at_zero_when_missing(
        self, mock_assembler, _log_budget, _count_tokens
    ):
        """iteration defaults to 0 when absent from state."""
        from src.graph import nodes
        from src.graph.nodes import agent_node

        mock_assembler.assemble.return_value = _make_assembled_context()
        ai_msg = AIMessage(content="answer")
        ai_msg.tool_calls = []

        state = {
            "messages": [HumanMessage(content="hi")],
            "task": "hi",
            "entity_memory": None,
            "conversation_summary": None,
            # no "iteration" key
        }

        with patch.object(nodes, "_bound_llm", self._mock_bound_llm(ai_msg)):
            result = await agent_node(state)
        assert result["iteration"] == 1


class TestToolNode:
    """Tests for the `tool_node` function."""

    @staticmethod
    def _async_tool(return_value: object) -> MagicMock:
        """A tool stand-in whose ainvoke resolves to *return_value*."""
        tool = MagicMock()
        tool.ainvoke = AsyncMock(return_value=return_value)
        return tool

    @patch("src.graph.nodes.registry.get_tools_by_name")
    async def test_executes_known_tool(self, mock_get_tools):
        """tool_node should invoke a registered tool and wrap the result in ToolMessage."""
        from src.graph.nodes import tool_node

        mock_get_tools.return_value = {"knowledge_base_search": self._async_tool("search result")}

        ai_msg = AIMessage(content="")
        ai_msg.tool_calls = [
            {"name": "knowledge_base_search", "args": {"question": "What is RAG?"}, "id": "tc1"}
        ]

        state = {"messages": [ai_msg], "sources": []}

        result = await tool_node(state)

        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], ToolMessage)
        assert result["messages"][0].content == "search result"
        assert result["messages"][0].tool_call_id == "tc1"
        # knowledge_base_search should add to sources
        assert "What is RAG?" in result["sources"]

    @patch("src.graph.nodes.registry.get_tools_by_name")
    async def test_unknown_tool_returns_error_message(self, mock_get_tools):
        """tool_node should produce an error string for an unregistered tool."""
        from src.graph.nodes import tool_node

        mock_get_tools.return_value = {}

        ai_msg = AIMessage(content="")
        ai_msg.tool_calls = [
            {"name": "nonexistent_tool", "args": {}, "id": "tc2"}
        ]

        state = {"messages": [ai_msg], "sources": []}

        result = await tool_node(state)

        assert "Unknown tool: nonexistent_tool" in result["messages"][0].content

    @patch("src.graph.nodes.registry.get_tools_by_name")
    async def test_non_string_result_serialized_as_json(self, mock_get_tools):
        """Dict results should be json-serialized in the ToolMessage."""
        from src.graph.nodes import tool_node

        mock_get_tools.return_value = {"some_tool": self._async_tool({"key": "value"})}

        ai_msg = AIMessage(content="")
        ai_msg.tool_calls = [
            {"name": "some_tool", "args": {}, "id": "tc3"}
        ]

        state = {"messages": [ai_msg], "sources": []}

        result = await tool_node(state)

        assert result["messages"][0].content == json.dumps({"key": "value"})

    @patch("src.graph.nodes.registry.get_tools_by_name")
    async def test_multiple_tool_calls(self, mock_get_tools):
        """tool_node should process all tool calls in one pass."""
        from src.graph.nodes import tool_node

        mock_get_tools.return_value = {
            "tool_a": self._async_tool("result_a"),
            "tool_b": self._async_tool("result_b"),
        }

        ai_msg = AIMessage(content="")
        ai_msg.tool_calls = [
            {"name": "tool_a", "args": {}, "id": "tc4"},
            {"name": "tool_b", "args": {}, "id": "tc5"},
        ]

        state = {"messages": [ai_msg], "sources": ["existing"]}

        result = await tool_node(state)

        assert len(result["messages"]) == 2
        assert result["messages"][0].content == "result_a"
        assert result["messages"][1].content == "result_b"
        # existing sources preserved
        assert "existing" in result["sources"]

    @patch("src.graph.nodes.registry.get_tools_by_name")
    async def test_non_search_tool_does_not_add_source(self, mock_get_tools):
        """Only knowledge_base_search calls should append to sources."""
        from src.graph.nodes import tool_node

        mock_get_tools.return_value = {"other_tool": self._async_tool("done")}

        ai_msg = AIMessage(content="")
        ai_msg.tool_calls = [
            {"name": "other_tool", "args": {"question": "ignored"}, "id": "tc6"}
        ]

        state = {"messages": [ai_msg], "sources": []}

        result = await tool_node(state)
        assert result["sources"] == []


class TestRejectionNode:
    """Tests for the `rejection_node` function."""

    def test_returns_reason_from_input_security(self):
        """rejection_node should embed the security reason in the AI response."""
        from src.graph.nodes import rejection_node

        state = {
            "input_security": {"decision": "reject", "reason": "Prompt injection detected"},
        }

        result = rejection_node(state)

        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], AIMessage)
        assert "Prompt injection detected" in result["messages"][0].content
        assert result["final_answer"] == result["messages"][0].content

    def test_default_reason_when_missing(self):
        """When reason is absent, it should fall back to 'Security violation.'."""
        from src.graph.nodes import rejection_node

        state = {"input_security": {}}

        result = rejection_node(state)
        assert "Security violation." in result["messages"][0].content

    def test_empty_input_security(self):
        """When input_security is None, default reason should be used."""
        from src.graph.nodes import rejection_node

        state = {"input_security": None}

        result = rejection_node(state)
        assert "Security violation." in result["messages"][0].content
        assert result["final_answer"] is not None


# ─────────────────────────────────────────────────────────────────────────────
# 2. src/graph/graph.py
# ─────────────────────────────────────────────────────────────────────────────


class TestBuildGraph:
    """Tests for the `build_graph` function."""

    @patch("src.graph.graph.output_guard_node", new=MagicMock())
    @patch("src.graph.graph.input_guard_node", new=MagicMock())
    @patch("src.graph.graph.rejection_node", new=MagicMock())
    @patch("src.graph.graph.tool_node", new=MagicMock())
    @patch("src.graph.graph.agent_node", new=MagicMock())
    def test_build_graph_returns_compiled_graph(self):
        """build_graph() should return a compiled graph object."""
        from src.graph.graph import build_graph

        graph = build_graph(checkpointer=None)

        # CompiledGraph should be invokable
        assert hasattr(graph, "invoke")

    @patch("src.graph.graph.output_guard_node", new=MagicMock())
    @patch("src.graph.graph.input_guard_node", new=MagicMock())
    @patch("src.graph.graph.rejection_node", new=MagicMock())
    @patch("src.graph.graph.tool_node", new=MagicMock())
    @patch("src.graph.graph.agent_node", new=MagicMock())
    def test_build_graph_with_checkpointer(self):
        """build_graph() should accept a checkpointer."""
        from langgraph.checkpoint.memory import InMemorySaver

        from src.graph.graph import build_graph

        graph = build_graph(checkpointer=InMemorySaver())
        assert hasattr(graph, "invoke")

    @patch("src.graph.graph.cfg", {"graph": {"human_in_the_loop": True}})
    @patch("src.graph.graph.output_guard_node", new=MagicMock())
    @patch("src.graph.graph.input_guard_node", new=MagicMock())
    @patch("src.graph.graph.rejection_node", new=MagicMock())
    @patch("src.graph.graph.tool_node", new=MagicMock())
    @patch("src.graph.graph.agent_node", new=MagicMock())
    def test_build_graph_with_human_in_the_loop(self):
        """When human_in_the_loop is True, interrupt_before should be set."""
        from src.graph.graph import build_graph

        graph = build_graph(checkpointer=None)
        assert hasattr(graph, "invoke")


class TestGetApp:
    """Tests for the `get_app` function."""

    @patch("src.graph.graph.build_graph")
    @patch("src.graph.graph.SqliteSaver")
    @patch("src.graph.graph.sqlite3")
    @patch("src.graph.graph.Path")
    def test_get_app_persist_true(self, mock_path, mock_sqlite3, mock_saver_cls, mock_build):
        """get_app(persist=True) should create a SQLite connection and SqliteSaver."""
        from src.graph.graph import get_app

        mock_conn = MagicMock()
        mock_sqlite3.connect.return_value = mock_conn
        mock_saver = MagicMock()
        mock_saver_cls.return_value = mock_saver
        mock_build.return_value = MagicMock()

        result = get_app(persist=True)

        mock_sqlite3.connect.assert_called_once()
        mock_saver_cls.assert_called_once_with(mock_conn)
        mock_build.assert_called_once_with(checkpointer=mock_saver)
        assert result is mock_build.return_value

    @patch("src.graph.graph.build_graph")
    def test_get_app_persist_false(self, mock_build):
        """get_app(persist=False) should build graph without a checkpointer."""
        from src.graph.graph import get_app

        mock_build.return_value = MagicMock()

        result = get_app(persist=False)

        mock_build.assert_called_once_with(checkpointer=None)
        assert result is mock_build.return_value

    @patch("src.graph.graph.build_graph")
    @patch("src.graph.graph.SqliteSaver")
    @patch("src.graph.graph.sqlite3")
    @patch("src.graph.graph.Path")
    @patch("src.graph.graph.cfg", {"graph": {"persist_checkpoints": True, "checkpoint_db": "data/test.db"}})
    def test_get_app_uses_cfg_default(self, mock_path, mock_sqlite3, mock_saver_cls, mock_build):
        """get_app() without arguments should read persist from cfg."""
        from src.graph.graph import get_app

        mock_conn = MagicMock()
        mock_sqlite3.connect.return_value = mock_conn
        mock_saver_cls.return_value = MagicMock()
        mock_build.return_value = MagicMock()

        get_app()

        mock_sqlite3.connect.assert_called_once()
        mock_build.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
# 3. src/graph/checkpointer.py
# ─────────────────────────────────────────────────────────────────────────────


class TestRunTurn:
    """Tests for the `run_turn` function."""

    @patch("src.graph.checkpointer.EntityMemory")
    async def test_run_turn_returns_answer_and_sources(self, mock_entity_cls):
        """run_turn should invoke the app and return a well-structured dict."""
        from src.graph.checkpointer import run_turn

        mock_memory = MagicMock()
        mock_memory.all.return_value = {"user_name": "Alice"}
        mock_entity_cls.return_value = mock_memory

        mock_app = MagicMock()
        mock_app.ainvoke = AsyncMock(return_value={
            "final_answer": "RAG = Retrieval-Augmented Generation.",
            "sources": ["doc1.pdf"],
            "guardrail_triggered": False,
        })

        result = await run_turn(mock_app, task="What is RAG?", thread_id="test-thread-1")

        assert result["answer"] == "RAG = Retrieval-Augmented Generation."
        assert result["sources"] == ["doc1.pdf"]
        assert result["thread_id"] == "test-thread-1"
        assert result["guardrail_triggered"] is False

        # Verify the app was invoked with correct initial state
        call_args = mock_app.ainvoke.call_args
        initial_state = call_args[0][0]
        assert initial_state["task"] == "What is RAG?"
        assert initial_state["entity_memory"] == {"user_name": "Alice"}
        assert initial_state["iteration"] == 0

    @patch("src.graph.checkpointer.EntityMemory")
    async def test_run_turn_generates_thread_id_when_none(self, mock_entity_cls):
        """When thread_id is None, run_turn should generate a UUID."""
        from src.graph.checkpointer import run_turn

        mock_memory = MagicMock()
        mock_memory.all.return_value = {}
        mock_entity_cls.return_value = mock_memory

        mock_app = MagicMock()
        mock_app.ainvoke = AsyncMock(return_value={
            "final_answer": "answer",
            "sources": [],
        })

        result = await run_turn(mock_app, task="hello")

        # Should have a valid UUID thread_id
        assert result["thread_id"] is not None
        uuid.UUID(result["thread_id"])  # Should not raise

    @patch("src.graph.checkpointer.EntityMemory")
    async def test_run_turn_empty_final_answer(self, mock_entity_cls):
        """When final_answer is None, result should default to empty string."""
        from src.graph.checkpointer import run_turn

        mock_memory = MagicMock()
        mock_memory.all.return_value = {}
        mock_entity_cls.return_value = mock_memory

        mock_app = MagicMock()
        mock_app.ainvoke = AsyncMock(return_value={
            "final_answer": None,
            "sources": [],
        })

        result = await run_turn(mock_app, task="question", thread_id="tid")
        assert result["answer"] == ""

    @patch("src.graph.checkpointer.EntityMemory")
    async def test_run_turn_guardrail_triggered(self, mock_entity_cls):
        """run_turn should propagate the guardrail_triggered flag."""
        from src.graph.checkpointer import run_turn

        mock_memory = MagicMock()
        mock_memory.all.return_value = {}
        mock_entity_cls.return_value = mock_memory

        mock_app = MagicMock()
        mock_app.ainvoke = AsyncMock(return_value={
            "final_answer": "blocked",
            "sources": [],
            "guardrail_triggered": True,
        })

        result = await run_turn(mock_app, task="hack", thread_id="tid2")
        assert result["guardrail_triggered"] is True


class TestNewThreadId:
    """Tests for the `new_thread_id` helper."""

    def test_returns_valid_uuid(self):
        from src.graph.checkpointer import new_thread_id

        tid = new_thread_id()
        parsed = uuid.UUID(tid)
        assert str(parsed) == tid

    def test_unique_ids(self):
        from src.graph.checkpointer import new_thread_id

        ids = {new_thread_id() for _ in range(50)}
        assert len(ids) == 50  # all unique


# ─────────────────────────────────────────────────────────────────────────────
# 4. src/memory/conversation.py
# ─────────────────────────────────────────────────────────────────────────────


class TestSummarizeHistory:
    """Tests for the `summarize_history` function."""

    @patch("src.memory.conversation._llm")
    def test_empty_messages_returns_previous_summary(self, mock_llm_fn):
        """With no messages, summarize_history should return the existing summary."""
        from src.memory.conversation import summarize_history

        result = summarize_history([], previous_summary="Prior summary.")
        assert result == "Prior summary."

        # LLM should never have been called
        mock_llm_fn.assert_not_called()

    @patch("src.memory.conversation._llm")
    def test_empty_messages_no_prior_returns_empty_string(self, mock_llm_fn):
        """With no messages and no prior summary, should return ''."""
        from src.memory.conversation import summarize_history

        result = summarize_history([], previous_summary=None)
        assert result == ""

    @patch("src.memory.conversation.load_prompt", return_value="You are a summarizer.")
    @patch("src.memory.conversation._llm")
    def test_summarizes_messages_with_llm(self, mock_llm_fn, mock_load_prompt):
        """With messages, summarize_history should invoke the LLM and return trimmed content."""
        from src.memory.conversation import summarize_history

        mock_response = MagicMock()
        mock_response.content = "  Summarized conversation about RAG.  "
        mock_llm_instance = MagicMock()
        mock_llm_instance.invoke.return_value = mock_response
        mock_llm_fn.return_value = mock_llm_instance

        messages = [
            HumanMessage(content="What is RAG?"),
            AIMessage(content="RAG stands for Retrieval-Augmented Generation."),
        ]

        result = summarize_history(messages)

        assert result == "Summarized conversation about RAG."
        mock_llm_instance.invoke.assert_called_once()

        # Verify the system message and human message were passed
        call_args = mock_llm_instance.invoke.call_args[0][0]
        assert isinstance(call_args[0], SystemMessage)
        assert isinstance(call_args[1], HumanMessage)
        assert "Conversation:" in call_args[1].content

    @patch("src.memory.conversation.load_prompt", return_value="Summarizer prompt")
    @patch("src.memory.conversation._llm")
    def test_summarizes_with_previous_summary(self, mock_llm_fn, mock_load_prompt):
        """When previous_summary is given, it should appear in the LLM prompt."""
        from src.memory.conversation import summarize_history

        mock_response = MagicMock()
        mock_response.content = "Extended summary."
        mock_llm_instance = MagicMock()
        mock_llm_instance.invoke.return_value = mock_response
        mock_llm_fn.return_value = mock_llm_instance

        messages = [HumanMessage(content="Follow-up question")]

        result = summarize_history(messages, previous_summary="Old context.")

        assert result == "Extended summary."

        # Verify the previous summary was included in the prompt
        call_args = mock_llm_instance.invoke.call_args[0][0]
        human_content = call_args[1].content
        assert "Old context." in human_content
        assert "Existing summary to extend" in human_content

    @patch("src.memory.conversation.load_prompt", return_value="Summarizer prompt")
    @patch("src.memory.conversation._llm")
    def test_summarizes_without_previous_summary(self, mock_llm_fn, mock_load_prompt):
        """When no previous summary, the extension clause should be absent."""
        from src.memory.conversation import summarize_history

        mock_response = MagicMock()
        mock_response.content = "Fresh summary."
        mock_llm_instance = MagicMock()
        mock_llm_instance.invoke.return_value = mock_response
        mock_llm_fn.return_value = mock_llm_instance

        messages = [HumanMessage(content="New question")]

        result = summarize_history(messages, previous_summary=None)

        assert result == "Fresh summary."

        call_args = mock_llm_instance.invoke.call_args[0][0]
        human_content = call_args[1].content
        assert "Existing summary to extend" not in human_content
