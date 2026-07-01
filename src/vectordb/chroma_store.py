"""Chroma vector store wrapper (local dev backend)."""
from __future__ import annotations

import chromadb
import httpx
import structlog
from chromadb.config import Settings as ChromaSettings

from src.config import settings

logger = structlog.get_logger()


def get_chroma_client() -> chromadb.ClientAPI:
    """Return an HTTP client if Chroma server is reachable, else fall back to
    a persistent local client so that ``make ingest`` works without Docker."""
    try:
        client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # Probe the server to confirm it's alive
        client.heartbeat()
        logger.info("chroma_client", mode="http", host=settings.chroma_host, port=settings.chroma_port)
        return client
    except (httpx.ConnectError, httpx.RemoteProtocolError, ValueError):
        logger.info(
            "chroma_client_fallback",
            mode="persistent",
            path="chroma/",
        )
        return chromadb.PersistentClient(
            path="chroma/",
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
