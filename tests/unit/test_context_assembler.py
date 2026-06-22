"""Unit tests for the context assembler."""
from __future__ import annotations

from src.core.context_assembler import ContextAssembler


def test_assemble_basic() -> None:
    assembler = ContextAssembler()
    ctx = assembler.assemble(user_message="What is RAG?")
    assert ctx.system_prompt.token_count > 0
    assert ctx.user_message is not None
    assert ctx.total_tokens > 0


def test_assemble_injects_memory(sample_entity_memory: dict[str, str]) -> None:
    assembler = ContextAssembler()
    ctx = assembler.assemble(
        user_message="Hi", entity_memory=sample_entity_memory
    )
    assert "user_name" in ctx.system_prompt.content
    assert ctx.entity_memory is not None


def test_to_api_messages_includes_docs(sample_docs: list[str]) -> None:
    assembler = ContextAssembler()
    ctx = assembler.assemble(user_message="Explain", retrieved_docs=sample_docs)
    system, messages = assembler.to_api_messages(ctx)
    assert "<retrieved_context>" in messages[0]["content"]
    assert system.startswith("<role>")
