"""
Knowledge-base retrieval tool — the agent's primary tool.

Wraps the LlamaIndex query engine as a LangChain tool so LangGraph nodes can
call it. Returns both a synthesized answer and the raw source chunks (used for
faithfulness evals and citations).

Source metadata is scrubbed of sensitive internal fields before being surfaced
to callers — only the file name (not the full path) and the page label are
exposed.
"""
from __future__ import annotations

from functools import lru_cache

import structlog
from langchain_core.tools import tool

from src.core.exceptions import RetrievalError
from src.ingestion.llamaindex_pipeline import load_index
from src.retrieval.llamaindex_retriever import build_query_engine

logger = structlog.get_logger()

# Metadata keys that are safe to surface to callers.
# Anything NOT in this set is stripped before the result leaves this module.
_SAFE_METADATA_KEYS: frozenset[str] = frozenset(
    {"file_name", "page_label", "document_title"}
)


def _scrub_metadata(raw_metadata: dict) -> dict:
    """
    Return a copy of *raw_metadata* containing only whitelisted keys.

    This prevents internal file paths, node IDs, vector-store internals,
    and any injected PII from leaking into API responses.
    """
    return {k: v for k, v in raw_metadata.items() if k in _SAFE_METADATA_KEYS}


@lru_cache(maxsize=1)
def _query_engine():  # noqa: ANN202 — LlamaIndex engine type is internal
    """Lazily build and cache the query engine over the configured backend."""
    return build_query_engine(load_index())


def kb_search(question: str) -> dict:
    """Query the knowledge base. Returns {answer, contexts, sources}."""
    try:
        response = _query_engine().query(question)
    except Exception as exc:  # noqa: BLE001 — surface as a typed error
        raise RetrievalError(f"Knowledge-base query failed: {exc}") from exc

    source_nodes = getattr(response, "source_nodes", [])
    contexts = [n.node.get_content() for n in source_nodes]

    # Only expose scrubbed metadata; fall back to an opaque placeholder if
    # no safe field is available so callers always get a consistent structure.
    sources = []
    for n in source_nodes:
        safe = _scrub_metadata(n.node.metadata)
        label = safe.get("file_name") or safe.get("document_title") or "unknown source"
        sources.append(label)

    logger.info("kb_search", question=question[:80], hits=len(contexts))
    return {"answer": str(response), "contexts": contexts, "sources": sources}


@tool("knowledge_base_search")
def knowledge_base_search(question: str) -> str:
    """Search the internal knowledge base for information relevant to the question.

    Use this whenever the user asks something that may be answered by ingested
    documents. Returns a grounded answer drawn from the knowledge base.
    """
    return kb_search(question)["answer"]
