"""Chroma vector store wrapper (local dev backend)."""
from __future__ import annotations

import chromadb
import structlog
from chromadb.config import Settings as ChromaSettings

from src.config import settings

logger = structlog.get_logger()


def get_chroma_client() -> chromadb.HttpClient:
    return chromadb.HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_or_create_collection(name: str | None = None) -> chromadb.Collection:
    client = get_chroma_client()
    col_name = name or settings.chroma_collection
    collection = client.get_or_create_collection(
        name=col_name,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info("chroma_collection", name=col_name, count=collection.count())
    return collection
