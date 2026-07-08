.PHONY: install dev dev-stop serve ingest test test-unit test-integration test-e2e lint format eval eval-quick audit prompts-reload clean help

install:  ## Install all dependencies and dev tools
	pip install -e ".[dev,eval]"
	pre-commit install
	@echo "✅ Dependencies installed"

dev:  ## Start local stack (Chroma + Qdrant) via Docker
	docker compose up -d
	@echo "🚀 Vector DBs up — Chroma:8001  Qdrant:6333"

dev-stop:  ## Stop local stack
	docker compose down

serve:  ## Run the FastAPI service locally with reload
	uvicorn src.api.main:app --reload --port $${APP_PORT:-8000}

ingest:  ## Ingest documents from data/raw into the knowledge base
	python scripts/ingest.py --dir data/raw

test:  ## Run full test suite with coverage
	pytest tests/

test-unit:  ## Run unit tests only (fast, no external calls)
	pytest tests/unit/ -v

test-integration:  ## Run integration tests (requires live APIs + ingested KB)
	pytest tests/integration/ -v -m integration

test-e2e:  ## Run E2E browser tests for the web UI (requires playwright browsers)
	pytest tests/e2e/ -v --no-cov -p no:asyncio

lint:  ## Check code style and types
	ruff check src/ tests/
	mypy src/

format:  ## Auto-fix style issues
	ruff check --fix src/ tests/
	ruff format src/ tests/

eval:  ## Run the full evaluation suite (RAGAS + custom metrics)
	python evals/run_evals.py

eval-rag:  ## Run evals on the raw LlamaIndex RAG pipeline
	python evals/run_evals.py --pipeline rag

eval-agent:  ## Run evals on the full LangGraph agent
	python evals/run_evals.py --pipeline agent

eval-all:  ## Run evals on both pipelines
	python evals/run_evals.py --pipeline rag agent

eval-quick:  ## Run evals on first 3 examples only
	python evals/run_evals.py --limit 3

eval-report:  ## Show latest eval results
	ls -t evals/results/*.json | head -1 | xargs python -m json.tool

audit:  ## Print the assembled context for inspection
	python scripts/audit_context.py --message "What is context engineering?"

prompts-reload:  ## Hot-reload prompts (dev only)
	python -c "from src.core.prompt_manager import reload_prompts; reload_prompts(); print('Prompts reloaded')"

clean:  ## Remove all caches and build artifacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist/ *.egg-info htmlcov/

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*##' Makefile | \
	  awk 'BEGIN{FS=":.*##"}{printf "\033[36m%-20s\033[0m %s\n",$$1,$$2}'
