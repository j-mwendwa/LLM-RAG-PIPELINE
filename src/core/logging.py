"""Structured logging setup with request context."""

from __future__ import annotations

import logging

import structlog

from src.config import settings


def setup_logging() -> None:
    """Call once at app startup."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            # Formats exc_info so exceptions appear in both JSON and console logs.
            structlog.processors.ExceptionRenderer(),
            structlog.dev.ConsoleRenderer()
            if settings.app_env == "development"
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )

    # Silence noisy third-party stdlib loggers that structlog doesn't route.
    # langchain-google-genai warns once per tool-schema key it can't map to
    # Gemini's function-declaration format (e.g. "$schema") — pure noise emitted
    # on every turn for each MCP tool.
    logging.getLogger("langchain_google_genai").setLevel(logging.ERROR)
