from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()


def print_summary(results: dict[str, Any]) -> None:
    pipeline = results.get("pipeline", "?")
    ts = results.get("timestamp", "?")
    print(f"\n{'=' * 52}")
    print(f"  Evaluation Results — {pipeline} Pipeline")
    print(f"  {ts}")
    print(f"{'=' * 52}")

    ragas = results.get("ragas_scores")
    if ragas:
        print("\n  RAGAS Metrics:")
        for name, score in ragas.items():
            bar = _bar(score)
            print(f"    {name:22s}: {score:.3f}  {bar}")

    custom = results.get("custom_metrics", {})
    if custom:
        print("\n  Custom Metrics:")
        for name, score in custom.items():
            if isinstance(score, float):
                bar = _bar(score)
                print(f"    {name:22s}: {score:<8.3f} {bar}")
            else:
                print(f"    {name:22s}: {score}")

    deepeval = results.get("deepeval_scores")
    if deepeval:
        print("\n  DeepEval Metrics:")
        for name, score in deepeval.items():
            bar = _bar(score)
            print(f"    {name:22s}: {score:.3f}  {bar}")

    examples = results.get("examples", [])
    if examples:
        print("\n  Per-Example Breakdown:")
        for ex in examples:
            q = ex.get("question", "")[:50]
            lat = ex.get("latency_ms", 0)
            src = ex.get("citation_accuracy", 0)
            tok = ex.get("token_efficiency", 0)
            marker = "✓" if src > 0.5 else "✗"
            print(f"    {marker} q: {q}")
            print(f"       latency={lat:.0f}ms  citation={src:.2f}  tok_eff={tok:.3f}")

    print(f"\n{'=' * 52}\n")


def _bar(score: float, width: int = 20) -> str:
    filled = int(score * width)
    filled = max(0, min(filled, width))
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}]"


def save_results(results: dict[str, Any], results_dir: str | Path = "evals/results") -> Path:
    p = Path(results_dir)
    p.mkdir(parents=True, exist_ok=True)
    pipeline = results.get("pipeline", "eval")
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    path = p / f"{pipeline}_{ts}.json"
    path.write_text(json.dumps(results, indent=2, default=str))
    logger.info("results_saved", path=str(path))
    return path


def generate_markdown(results: dict[str, Any]) -> str:
    pipeline = results.get("pipeline", "?")
    ts = results.get("timestamp", "?")
    lines = [
        f"# Evaluation Report — {pipeline} Pipeline",
        f"**Timestamp:** {ts}",
        f"**Examples:** {len(results.get('examples', []))}",
        "",
        "## RAGAS Metrics",
    ]
    ragas = results.get("ragas_scores")
    if ragas:
        lines.append("| Metric | Score |")
        lines.append("|--------|-------|")
        for name, score in ragas.items():
            lines.append(f"| {name} | {score:.3f} |")
    else:
        lines.append("_N/A_")

    lines.extend(["", "## Custom Metrics"])
    custom = results.get("custom_metrics", {})
    if custom:
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        for name, score in custom.items():
            lines.append(f"| {name} | {score} |")
    else:
        lines.append("_N/A_")

    lines.extend(["", "## Per-Example Details"])
    for ex in results.get("examples", []):
        lines.append(f"- **Q:** {ex.get('question', '')[:60]}")
        lines.append(f"  - Latency: {ex.get('latency_ms', 0):.0f}ms")
        lines.append(f"  - Citation: {ex.get('citation_accuracy', 0):.2f}")
        lines.append(f"  - Token eff: {ex.get('token_efficiency', 0):.3f}")

    return "\n".join(lines)
