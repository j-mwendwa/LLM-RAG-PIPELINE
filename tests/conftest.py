"""
Shared pytest fixtures used across unit and integration test suites.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


@pytest.fixture
def sample_docs() -> list[str]:
    return [
        "Context engineering is the practice of designing what an LLM receives.",
        "Hybrid search combines dense vector similarity with sparse BM25 keyword search.",
    ]


@pytest.fixture
def sample_entity_memory() -> dict[str, str]:
    return {"user_name": "Alex", "preferred_language": "Python"}


@pytest.fixture
def clean_state() -> dict:
    """Minimal clean AgentState dict for unit-testing graph nodes/edges."""
    from langchain_core.messages import HumanMessage
    return {
        "messages": [HumanMessage(content="What is RAG?")],
        "task": "What is RAG?",
        "entity_memory": {},
        "conversation_summary": None,
        "sources": [],
        "final_answer": None,
        "iteration": 0,
        "max_iterations": 8,
        "input_security": None,
    }


@pytest.fixture
def blocked_state(clean_state: dict) -> dict:
    """State with a blocked input guardrail."""
    return {
        **clean_state,
        "final_answer": "Your request could not be processed.",
        "input_security": {"decision": "reject", "reason": "Your request could not be processed."},
    }


@pytest.fixture
def mock_app() -> MagicMock:
    """A mock LangGraph app that returns a successful result."""
    app = MagicMock()
    app.invoke.return_value = {
        "final_answer": "RAG stands for Retrieval-Augmented Generation.",
        "sources": ["doc1.pdf"],
        "guardrail_triggered": False,
        "messages": [],
        "iteration": 1,
    }
    return app
