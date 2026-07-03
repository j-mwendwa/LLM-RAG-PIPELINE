"""
Integration test for the agent graph — requires a live GOOGLE_API_KEY and an
ingested knowledge base. Marked `integration` so it's skipped in CI by default.
"""
from __future__ import annotations

import pytest

from src.graph.checkpointer import run_turn
from src.graph.graph import get_app


@pytest.mark.integration
async def test_agent_answers_question() -> None:
    app = get_app(persist=False)
    result = await run_turn(app, "What is in the knowledge base?")
    assert isinstance(result["answer"], str)
    assert "thread_id" in result
