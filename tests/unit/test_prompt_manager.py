"""Unit tests for the prompt manager."""
from __future__ import annotations

import pytest

from src.core.exceptions import PromptNotFoundError
from src.core.prompt_manager import load_prompt, reload_prompts


def test_load_main_prompt() -> None:
    content = load_prompt("main", "v1")
    assert "<role>" in content


def test_missing_prompt_raises() -> None:
    with pytest.raises(PromptNotFoundError):
        load_prompt("does_not_exist", "v99")


def test_reload_clears_cache() -> None:
    load_prompt("main", "v1")
    reload_prompts()  # should not raise
