"""Shared pytest fixtures."""
from __future__ import annotations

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
