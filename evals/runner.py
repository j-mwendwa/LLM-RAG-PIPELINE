from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

import structlog

from evals.config import EvalConfig
from evals.loader import load_dataset, validate_dataset
from evals.metrics import (
    MetricsCollector,
    run_deepeval_metrics,
    run_llm_judge_metrics,
    run_ragas_metrics,
)
from evals.pipeline import AgentPipeline, EvalPipeline, RagPipeline
from evals.reporting import generate_markdown, print_summary, save_results

logger = structlog.get_logger()


def _build_pipeline(name: str, config: EvalConfig) -> EvalPipeline:
    if name == "rag":
        return RagPipeline()
    if name == "agent":
        return AgentPipeline(max_iterations=config.max_agent_iterations)
    msg = f"Unknown pipeline: {name}. Choose from: rag, agent"
    raise ValueError(msg)


def run_pipeline_eval(
    pipeline: EvalPipeline,
    config: EvalConfig,
) -> dict[str, Any]:
    examples = load_dataset(config.dataset_path)
    errors = validate_dataset(examples)
    if errors:
        for e in errors:
            logger.warning("dataset_validation_warning", error=e)

    if config.batch_size:
        examples = examples[: config.batch_size]

    logger.info(
        "eval_started",
        pipeline=pipeline.name,
        example_count=len(examples),
    )

    collector = MetricsCollector()
    questions: list[str] = []
    answers: list[str] = []
    contexts_list: list[list[str]] = []
    ground_truths: list[str] = []

    for i, ex in enumerate(examples):
        logger.debug("evaluating", question=ex.question[:60])
        if i > 0 and config.query_delay_seconds > 0:
            logger.debug("rate_limit_delay", seconds=config.query_delay_seconds)
            time.sleep(config.query_delay_seconds)
        result = pipeline.query(ex.question)

        questions.append(ex.question)
        answers.append(result.get("answer", ""))
        contexts_list.append(result.get("contexts", []))
        ground_truths.append(ex.ground_truth)

        collector.record(
            question=ex.question,
            answer=result.get("answer", ""),
            contexts=result.get("contexts", []),
            ground_truth=ex.ground_truth,
            sources=result.get("sources", []),
            latency_ms=result.get("latency_ms", 0),
            token_count=result.get("token_count"),
        )

    ragas_scores: dict[str, float] = {}
    if config.run_ragas:
        has_contexts = any(bool(c) for c in contexts_list)
        if has_contexts:
            ragas_scores = run_ragas_metrics(
                questions=questions,
                answers=answers,
                contexts=contexts_list,
                ground_truths=ground_truths,
                metric_names=config.ragas_metrics,
            )
        else:
            logger.info("ragas_skipped_no_contexts")

    deepeval_scores: dict[str, float] = {}
    if config.run_custom_metrics and any(bool(c) for c in contexts_list):
        deepeval_scores = run_deepeval_metrics(
            questions=questions,
            answers=answers,
            contexts=contexts_list,
            ground_truths=ground_truths,
        )

    llm_judge_scores: dict[str, float] = {}
    if answers and ground_truths:
        llm_judge_scores = run_llm_judge_metrics(
            questions=questions,
            answers=answers,
            ground_truths=ground_truths,
            model_name=config.llm_as_judge_model,
        )

    custom_metrics = collector.summary()

    eval_results: dict[str, Any] = {
        "pipeline": pipeline.name,
        "timestamp": datetime.now(UTC).isoformat(),
        "example_count": len(examples),
        "config": {
            "dataset_path": config.dataset_path,
            "batch_size": config.batch_size,
            "max_agent_iterations": config.max_agent_iterations,
        },
        "examples": collector.results,
        "custom_metrics": custom_metrics,
        "ragas_scores": ragas_scores,
        "deepeval_scores": deepeval_scores,
        "llm_judge_scores": llm_judge_scores,
    }

    logger.info(
        "eval_completed",
        pipeline=pipeline.name,
        custom_metrics=custom_metrics,
        ragas=ragas_scores,
    )

    return eval_results


def run_evals(config: EvalConfig | None = None) -> list[dict[str, Any]]:
    cfg = config or EvalConfig()
    all_results: list[dict[str, Any]] = []

    for name in cfg.pipelines:
        try:
            pipeline = _build_pipeline(name, cfg)
        except ValueError as exc:
            logger.error("pipeline_build_failed", pipeline=name, error=str(exc))
            continue

        results = run_pipeline_eval(pipeline, cfg)
        print_summary(results)

        path = save_results(results, cfg.results_dir)
        md = generate_markdown(results)
        md_path = path.with_suffix(".md")
        md_path.write_text(md)
        logger.info("markdown_report_saved", path=str(md_path))

        all_results.append(results)

    return all_results
