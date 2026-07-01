from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import structlog
from langchain_core.messages import HumanMessage

logger = structlog.get_logger()


class EvalPipeline(ABC):
    @abstractmethod
    def query(self, question: str) -> dict[str, Any]:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...


class RagPipeline(EvalPipeline):
    def __init__(self) -> None:
        from src.ingestion.llamaindex_pipeline import load_index
        from src.retrieval.llamaindex_retriever import build_query_engine

        self._engine = build_query_engine(load_index())
        self._name = "rag"

    @property
    def name(self) -> str:
        return self._name

    def query(self, question: str) -> dict[str, Any]:
        start = time.perf_counter()
        response = self._engine.query(question)
        elapsed = time.perf_counter() - start

        source_nodes = getattr(response, "source_nodes", [])
        contexts = [n.node.get_content() for n in source_nodes]
        sources = []
        for n in source_nodes:
            meta = n.node.metadata
            sources.append(meta.get("file_name") or meta.get("document_title") or "unknown")

        return {
            "answer": str(response),
            "contexts": contexts or [],
            "sources": sources,
            "latency_ms": round(elapsed * 1000, 1),
        }


class AgentPipeline(EvalPipeline):
    def __init__(self, max_iterations: int = 8) -> None:
        from src.graph.graph import get_app

        self._app = get_app(persist=False)
        self._max_iterations = max_iterations
        self._name = "agent"

    @property
    def name(self) -> str:
        return self._name

    def query(self, question: str) -> dict[str, Any]:
        start = time.perf_counter()
        result = self._app.invoke({
            "messages": [HumanMessage(content=question)],
            "task": question,
            "entity_memory": {},
            "conversation_summary": None,
            "sources": [],
            "final_answer": None,
            "iteration": 0,
            "max_iterations": self._max_iterations,
            "input_security": None,
        })
        elapsed = time.perf_counter() - start

        answer = result.get("final_answer", "")
        sources: list[str] = result.get("sources", [])

        tool_calls = 0
        for msg in result.get("messages", []):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tool_calls += 1

        return {
            "answer": str(answer) if answer else "",
            "contexts": [],
            "sources": sources,
            "latency_ms": round(elapsed * 1000, 1),
            "tool_calls": tool_calls,
            "iterations": result.get("iteration", 0),
        }
