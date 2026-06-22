"""LangSmith tracing setup — enables tracing for LangChain/LangGraph calls."""
from __future__ import annotations

import os

import structlog

from src.config import settings

logger = structlog.get_logger()


def setup_langsmith() -> None:
    """Enable LangSmith tracing if configured."""
    if not settings.langsmith_api_key:
        logger.info("langsmith_disabled", reason="no LANGSMITH_API_KEY")
        return
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    if settings.langsmith_project:
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
    logger.info("langsmith_enabled", project=settings.langsmith_project)
