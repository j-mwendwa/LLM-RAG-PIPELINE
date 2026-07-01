from __future__ import annotations

from typing import Any

import structlog

logger = structlog.get_logger()


def compute_token_efficiency(answer: str, token_count: int | None = None) -> float:
    if token_count is None or token_count == 0:
        return 0.0
    if not answer:
        return 0.0
    return token_count / len(answer)


def compute_citation_accuracy(answer: str, sources: list[str]) -> float:
    if not sources:
        return 0.0
    cited = sum(1 for s in sources if s.lower() in answer.lower())
    return cited / len(sources)


def run_ragas_metrics(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
    metric_names: list[str] | None = None,
) -> dict[str, float]:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except (ImportError, Exception) as exc:
        logger.warning("ragas_import_failed", error=str(exc))
        return {}

    _metric_map = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_recall": context_recall,
        "context_precision": context_precision,
    }

    names = metric_names or list(_metric_map)
    metrics = [_metric_map[n] for n in names if n in _metric_map]

    if not metrics:
        logger.warning("no_ragas_metrics_configured")
        return {}

    rows = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }

    try:
        dataset = Dataset.from_dict(rows)
        logger.info("ragas_evaluating", example_count=len(questions), metrics=names)
        scores = evaluate(dataset, metrics=metrics)
        result: dict[str, float] = {}
        for name in names:
            if name in scores:
                result[name] = round(float(scores[name]), 4)
        return result
    except Exception as exc:
        logger.warning("ragas_evaluation_failed", error=str(exc))
        return {}


def run_deepeval_metrics(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> dict[str, float]:
    try:
        from deepeval import evaluate as deepeval_evaluate
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            FaithfulnessMetric,
        )
        from deepeval.test_case import LLMTestCase
    except ImportError:
        logger.info("deepeval_not_installed_skipping")
        return {}

    test_cases = [
        LLMTestCase(
            input=q,
            actual_output=a,
            expected_output=gt,
            retrieval_context=ctx,
        )
        for q, a, gt, ctx in zip(questions, answers, ground_truths, contexts, strict=False)
    ]

    metrics = [
        FaithfulnessMetric(threshold=0.7),
        AnswerRelevancyMetric(threshold=0.7),
    ]

    logger.info("deepeval_evaluating", example_count=len(test_cases))
    try:
        results = deepeval_evaluate(test_cases, metrics=metrics)
        return {
            "deepeval_faithfulness": round(float(results[0]), 4)
            if results
            else 0.0,
        }
    except Exception as exc:
        logger.warning("deepeval_failed", error=str(exc))
        return {}


def run_llm_judge_metrics(
    questions: list[str],
    answers: list[str],
    ground_truths: list[str],
    model_name: str = "gemini-2.5-flash",
) -> dict[str, float]:
    try:
        import google.generativeai as genai
    except ImportError:
        logger.warning("google_generativeai_not_installed")
        return {}

    from src.config import settings

    genai.configure(api_key=settings.google_api_key)
    model = genai.GenerativeModel(model_name)

    completeness_scores: list[float] = []
    for q, a, gt in zip(questions, answers, ground_truths, strict=False):
        if not a or not gt:
            completeness_scores.append(0.0)
            continue
        prompt = f"""You are evaluating a RAG system's answer.
Question: {q}
Ground truth: {gt}
Answer: {a}

Score the answer on completeness (0.0 - 1.0):
- 1.0: Answer covers everything in the ground truth
- 0.5: Answer covers some but not all
- 0.0: Answer does not address the ground truth at all

Return ONLY a number between 0.0 and 1.0."""
        try:
            resp = model.generate_content(prompt)
            score = float(str(resp.text).strip())
            completeness_scores.append(max(0.0, min(1.0, score)))
        except Exception as exc:
            logger.warning("llm_judge_failed", question=q[:40], error=str(exc))
            completeness_scores.append(0.0)

    avg = sum(completeness_scores) / len(completeness_scores) if completeness_scores else 0.0
    return {"llm_completeness": round(avg, 4)}


class MetricsCollector:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def record(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth: str,
        sources: list[str],
        latency_ms: float,
        token_count: int | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth,
            "sources": sources,
            "latency_ms": round(latency_ms, 1),
            "token_count": token_count,
            "token_efficiency": round(compute_token_efficiency(answer, token_count), 4),
            "citation_accuracy": round(compute_citation_accuracy(answer, sources), 4),
        }
        self.results.append(entry)
        return entry

    def summary(self) -> dict[str, float]:
        if not self.results:
            return {}
        latencies = [r["latency_ms"] for r in self.results]
        token_effs = [r["token_efficiency"] for r in self.results]
        citations = [r["citation_accuracy"] for r in self.results]
        return {
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
            "min_latency_ms": round(min(latencies), 1),
            "max_latency_ms": round(max(latencies), 1),
            "avg_token_efficiency": round(sum(token_effs) / len(token_effs), 4),
            "avg_citation_accuracy": round(sum(citations) / len(citations), 4),
        }
