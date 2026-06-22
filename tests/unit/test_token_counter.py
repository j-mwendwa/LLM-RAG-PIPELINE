"""Unit tests for token counting."""
from __future__ import annotations

from src.core.token_counter import count_messages_tokens, count_tokens


def test_count_tokens_nonzero() -> None:
    assert count_tokens("hello world") > 0


def test_count_tokens_empty() -> None:
    assert count_tokens("") == 0


def test_count_messages_tokens_string_content() -> None:
    messages = [{"role": "user", "content": "hello world"}]
    assert count_messages_tokens(messages) == count_tokens("hello world")


def test_count_messages_tokens_block_content() -> None:
    messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
    assert count_messages_tokens(messages) == count_tokens("hello")
