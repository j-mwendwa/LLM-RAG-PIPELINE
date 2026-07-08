"""
Conversation memory — rolling summary of the dialogue so far.

Long histories blow the token budget; instead we keep a running summary that the
ContextAssembler injects. LangGraph's checkpointer persists the raw message list;
this module produces the compressed view used for context assembly.
"""

from __future__ import annotations

from functools import lru_cache

import structlog
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import cfg, settings
from src.core.prompt_manager import load_prompt

logger = structlog.get_logger()


@lru_cache(maxsize=1)
def _llm() -> ChatGoogleGenerativeAI:
    """Cached Gemini client — created once, reused for all summarisation calls."""
    return ChatGoogleGenerativeAI(
        model=cfg.get("llm", {}).get("default_model", "gemini-2.5-flash"),
        google_api_key=settings.google_api_key,
        max_tokens=cfg.get("llm", {}).get("max_tokens", 1024),
    )


def summarize_history(messages: list[BaseMessage], previous_summary: str | None = None) -> str:
    """Roll the conversation into a compact summary for context injection."""
    if not messages:
        return previous_summary or ""

    transcript = "\n".join(
        f"{getattr(m, 'type', 'msg')}: {getattr(m, 'content', '')}" for m in messages
    )
    system = load_prompt("summarizer_system")
    prior = f"\n\nExisting summary to extend:\n{previous_summary}" if previous_summary else ""

    response = _llm().invoke(
        [
            SystemMessage(content=system),
            HumanMessage(
                content=f"Conversation:\n{transcript}{prior}\n\nProduce an updated summary."
            ),
        ]
    )
    summary = str(response.content).strip()
    logger.info("history_summarized", turns=len(messages), summary_chars=len(summary))
    return summary
