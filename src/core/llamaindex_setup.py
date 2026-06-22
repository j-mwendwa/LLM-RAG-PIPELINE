"""
LlamaIndex global settings — call setup_llamaindex() at app startup.
Sets LLM, embeddings, and chunking globally so you don't pass them to
every object.
"""
from __future__ import annotations

import structlog
from llama_index.core import Settings as LISettings
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler

from src.config import cfg, settings

logger = structlog.get_logger()


def setup_llamaindex() -> None:
    """Configure LlamaIndex global settings from config.yaml + .env."""
    model_cfg = cfg.get("llm", {})

    # LLM
    if settings.anthropic_api_key:
        from llama_index.llms.anthropic import Anthropic

        LISettings.llm = Anthropic(
            model=model_cfg.get("default_model", "claude-sonnet-4-20250514"),
            max_tokens=model_cfg.get("max_tokens", 2048),
            api_key=settings.anthropic_api_key,
        )

    # Embeddings (local, no API cost)
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    LISettings.embed_model = HuggingFaceEmbedding(
        model_name=cfg.get("embeddings", {}).get("model", "BAAI/bge-small-en-v1.5")
    )

    # Chunk settings
    chunk_cfg = cfg.get("ingestion", {})
    LISettings.chunk_size = chunk_cfg.get("chunk_size", 512)
    LISettings.chunk_overlap = chunk_cfg.get("chunk_overlap", 64)

    if settings.app_env == "development":
        LISettings.callback_manager = CallbackManager(
            [LlamaDebugHandler(print_trace_on_end=False)]
        )

    logger.info(
        "llamaindex_configured",
        llm=str(LISettings.llm),
        chunk_size=LISettings.chunk_size,
    )
