"""
LlamaIndex ingestion pipeline:
Load → Transform (chunk, clean, enrich) → Embed → Store in the vector backend.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.extractors import TitleExtractor
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.config import cfg
from src.core.exceptions import IngestionError
from src.vectordb.factory import get_vector_store

logger = structlog.get_logger()


def build_ingestion_pipeline(vector_store: Any = None) -> IngestionPipeline:
    """Build a pipeline with sentence splitting + title extraction."""
    ingest_cfg = cfg.get("ingestion", {})
    transformations: list[Any] = [
        SentenceSplitter(
            chunk_size=ingest_cfg.get("chunk_size", 512),
            chunk_overlap=ingest_cfg.get("chunk_overlap", 64),
        ),
    ]
    if ingest_cfg.get("extract_titles", True):
        transformations.append(TitleExtractor(nodes=3))

    return IngestionPipeline(
        transformations=transformations,
        vector_store=vector_store,
        docstore=SimpleDocumentStore(),
    )


def ingest_directory(directory: str | Path, collection: str | None = None) -> VectorStoreIndex:
    """Load every document in a directory, chunk, embed, and store it."""
    directory = Path(directory)
    if not directory.exists():
        raise IngestionError(f"Ingestion directory not found: {directory}")

    logger.info("ingesting_directory", path=str(directory))
    docs = SimpleDirectoryReader(
        input_dir=str(directory), recursive=True, exclude_hidden=True
    ).load_data()
    logger.info("docs_loaded", count=len(docs))

    if not docs:
        raise IngestionError(f"No documents found under {directory}")

    vector_store = get_vector_store(collection)
    pipeline = build_ingestion_pipeline(vector_store)
    nodes = pipeline.run(documents=docs, show_progress=True)
    logger.info("nodes_created", count=len(nodes))

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex(nodes, storage_context=storage_context)


def load_index(collection: str | None = None) -> VectorStoreIndex:
    """Open an existing index backed by the configured vector store."""
    vector_store = get_vector_store(collection)
    return VectorStoreIndex.from_vector_store(vector_store)
