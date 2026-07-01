from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class EvalConfig(BaseSettings):  # type: ignore[misc]
    model_config = SettingsConfigDict(
        env_prefix="EVAL_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    dataset_path: str = "evals/evals_datasets/sample_qa.jsonl"
    results_dir: str = "evals/results"
    run_ragas: bool = True
    run_custom_metrics: bool = True
    pipelines: list[str] = ["rag"]
    ragas_metrics: list[str] = [
        "faithfulness",
        "answer_relevancy",
        "context_recall",
        "context_precision",
    ]
    batch_size: int = 5
    max_agent_iterations: int = 8
    temperature: float = 0.0
    llm_as_judge_model: str = "gemini-2.5-flash"
    query_delay_seconds: float = 0.0
