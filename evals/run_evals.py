from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import structlog

from evals.config import EvalConfig
from evals.runner import run_evals
from src.core.llamaindex_setup import setup_llamaindex
from src.core.logging import setup_logging

logger = structlog.get_logger()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG evaluation suite — RAGAS + custom metrics + DeepEval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python evals/run_evals.py                          # default: rag pipeline\n"
            "  python evals/run_evals.py --pipeline rag agent      # both pipelines\n"
            "  python evals/run_evals.py --pipeline agent --limit 3\n"
            "  python evals/run_evals.py --skip-ragas\n"
        ),
    )
    parser.add_argument(
        "--pipeline",
        nargs="+",
        default=None,
        choices=["rag", "agent"],
        help="Pipeline(s) to evaluate (default: rag)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of eval examples (default: all)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to dataset JSONL (default: from EvalConfig)",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Skip RAGAS evaluation",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Results output directory (default: from EvalConfig)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds between each query to avoid rate limits (default: 0)",
    )
    args = parser.parse_args()

    setup_logging()
    setup_llamaindex()

    config = EvalConfig()
    if args.pipeline:
        config.pipelines = args.pipeline
    if args.dataset:
        config.dataset_path = args.dataset
    if args.skip_ragas:
        config.run_ragas = False
    if args.output:
        config.results_dir = args.output
    if args.delay:
        config.query_delay_seconds = args.delay

    logger.info(
        "eval_run_started",
        pipelines=config.pipelines,
        dataset=config.dataset_path,
        batch_size=config.batch_size,
        ragas=config.run_ragas,
    )

    results = run_evals(config)
    if not results:
        logger.error("no_results_produced")
        sys.exit(1)

    all_passed = all(
        r.get("custom_metrics", {}).get("avg_citation_accuracy", 0) > 0
        or not r.get("examples")
        for r in results
    )
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
