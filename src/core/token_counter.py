"""
Token counting utilities — measure before every LLM call.
Uses tiktoken for a fast, provider-agnostic approximation.
"""
from __future__ import annotations

import structlog
import tiktoken

logger = structlog.get_logger()
_ENC = tiktoken.get_encoding("cl100k_base")  # GPT-4 encoding — reasonable ~5% 
#approximation for Gemini


def count_tokens(text: str) -> int:
    """Rough token count — ~5% approximation for Gemini (no official tiktoken encoder available)."""
    return len(_ENC.encode(text))


def count_messages_tokens(messages: list[dict]) -> int:
    """Count tokens across a messages list."""
    total = 0
    for m in messages:
        content = m.get("content", "")
        if isinstance(content, str):
            total += count_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += count_tokens(block.get("text", ""))
    return total


def log_token_budget(label: str, used: int, budget: int = 100_000) -> None:
    pct = round(used / budget * 100, 1)
    logger.info("token_budget", label=label, used=used, budget=budget, pct=pct)
    if pct > 80:
        logger.warning("token_budget_high", used=used, budget=budget, pct=pct)
