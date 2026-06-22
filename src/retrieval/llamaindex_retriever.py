"""
LlamaIndex query engine builder with similarity filtering and optional reranking.
"""
from __future__ import annotations

import structlog
from llama_index.core import VectorStoreIndex
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.retrievers import VectorIndexRetriever

from src.config import cfg

logger = structlog.get_logger()


def build_query_engine(
    index: VectorStoreIndex,
    top_k: int | None = None,
    similarity_cutoff: float | None = None,
    use_reranker: bool | None = None,
) -> RetrieverQueryEngine:
    """Build a query engine with similarity filtering and optional Cohere reranking."""
    retrieval_cfg = cfg.get("retrieval", {})
    top_k = top_k if top_k is not None else retrieval_cfg.get("top_k", 5)
    similarity_cutoff = (
        similarity_cutoff
        if similarity_cutoff is not None
        else retrieval_cfg.get("similarity_cutoff", 0.7)
    )
    use_reranker = (
        use_reranker if use_reranker is not None else retrieval_cfg.get("use_reranker", False)
    )

    retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k * 2)
    postprocessors: list = [SimilarityPostprocessor(similarity_cutoff=similarity_cutoff)]

    if use_reranker:
        from llama_index.postprocessor.cohere_rerank import CohereRerank

        postprocessors.append(CohereRerank(top_n=top_k))

    logger.info("query_engine_built", top_k=top_k, cutoff=similarity_cutoff, rerank=use_reranker)
    return RetrieverQueryEngine(
        retriever=retriever,
        node_postprocessors=postprocessors,
        response_synthesizer=get_response_synthesizer(response_mode="compact"),
    )
