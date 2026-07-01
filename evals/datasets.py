from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import structlog

logger = structlog.get_logger()


@dataclass
class EvalExample:
    question: str
    ground_truth: str
    contexts: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


def load_dataset(path: str | Path) -> list[EvalExample]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Eval dataset not found: {p.absolute()}")
    examples: list[EvalExample] = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        examples.append(
            EvalExample(
                question=raw["question"],
                ground_truth=raw.get("ground_truth", ""),
                contexts=raw.get("contexts", []),
            )
        )
    logger.info("dataset_loaded", path=str(p), count=len(examples))
    return examples


def validate_dataset(examples: list[EvalExample]) -> list[str]:
    errors: list[str] = []
    for i, ex in enumerate(examples):
        if not ex.question.strip():
            errors.append(f"Example {i}: question is empty")
        if not ex.ground_truth.strip():
            errors.append(f"Example {i}: ground_truth is empty")
    return errors
