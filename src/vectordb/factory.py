"""
Vector-store factory — returns a LlamaIndex-compatible vector store for the
configured backend (chroma for dev, qdrant for prod).

Switch backends via VECTOR_BACKEND in .env without touching ingestion/retrieval code.
"""
from __future__ import annotations

from typing import Any

import structlog

from src.config import cfg, settings
from src.core.exceptions import ConfigError

logger = structlog.get_logger()


def get_vector_store(collection: str | None = None) -> Any:
    """Return a LlamaIndex vector store for the configured backend."""
    backend = settings.vector_backend.lower()
    name = collection or settings.chroma_collection
    dim = cfg.get("embeddings", {}).get("dim", 384)

    if backend == "chroma":
        from llama_index.vector_stores.chroma import ChromaVectorStore

        from src.vectordb.chroma_store import get_or_create_collection

        chroma_collection = get_or_create_collection(name)
        logger.info("vector_store_selected", backend="chroma", collection=name)
        return ChromaVectorStore(chroma_collection=chroma_collection)

    if backend == "qdrant":
        from llama_index.vector_stores.qdrant import QdrantVectorStore

        from src.vectordb.qdrant_store import ensure_collection, get_qdrant_client

        client = get_qdrant_client()
        ensure_collection(client, name, vector_size=dim)
        logger.info("vector_store_selected", backend="qdrant", collection=name)
        return QdrantVectorStore(client=client, collection_name=name, enable_hybrid=True)

    raise ConfigError(f"Unknown VECTOR_BACKEND '{backend}' (expected 'chroma' or 'qdrant')")

