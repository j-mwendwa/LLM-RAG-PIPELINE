"""
RAGAS evaluation suite for the RAG agent.

Metrics:
  - faithfulness:       Is the answer grounded in the retrieved context?
  - answer_relevancy:   Does the answer address the question?
  - context_recall:     Did retrieval surface the right documents?
  - context_precision:  Are the retrieved docs relevant (signal-to-noise)?

The pipeline wrapper drives the LlamaIndex query engine directly so we can capture
the retrieved contexts RAGAS needs. Run: `make eval` (after `pip install -e .[eval]`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import structlog

from src.core.llamaindex_setup import setup_llamaindex
from src.core.logging import setup_logging

logger = structlog.get_logger()
DATASET_PATH = Path("evals/datasets/sample_qa.jsonl")
RESULTS_DIR = Path("evals/results")


def load_dataset() -> list[dict]:
    return [json.loads(line) for line in DATASET_PATH.read_text().splitlines() if line.strip()]


class RagPipeline:
    """Adapter exposing .query(question) -> {answer, contexts, sources}."""

    def __init__(self) -> None:
        from src.ingestion.llamaindex_pipeline import load_index
        from src.retrieval.llamaindex_retriever import build_query_engine

        self._engine = build_query_engine(load_index())

    def query(self, question: str) -> dict:
        response = self._engine.query(question)
        contexts = [n.node.get_content() for n in getattr(response, "source_nodes", [])]
        return {"answer": str(response), "contexts": contexts or [str(response)]}


def run_ragas_eval(pipeline: RagPipeline, limit: int | None = None) -> dict:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    examples = load_dataset()
    if limit:
        examples = examples[:limit]

    rows: dict[str, list] = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": [],
    }
    for ex in examples:
        result = pipeline.query(ex["question"])
        rows["question"].append(ex["question"])
        rows["answer"].append(result["answer"])
        rows["contexts"].append(result["contexts"])
        rows["ground_truth"].append(ex.get("ground_truth", ""))

    scores = evaluate(
        Dataset.from_dict(rows),
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "ragas_results.json").write_text(
        json.dumps(scores.to_pandas().to_dict(orient="records"), indent=2)
    )

    print("\n=== RAGAS Evaluation Results ===")
    for metric in ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]:
        if metric in scores:
            print(f"  {metric:20s}: {scores[metric]:.3f}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    setup_logging()
    setup_llamaindex()
    run_ragas_eval(RagPipeline(), limit=args.limit)
