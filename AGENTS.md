# AGENTS.md — LLM-RAG-PIPELINE

## Entrypoints

- **API**: `src.api.main:app` — FastAPI, routes under `/api/v1/`
- **Ingest CLI**: `scripts/ingest.py --dir data/raw` (or POST `/api/v1/ingest`)
- **Audit CLI**: `scripts/audit_context.py --message "..."` (prints what the LLM sees)

## Architecture

```
FastAPI → input_guardrail → agent ↔ tools (loop) → output_guardrail → END
                              ↕
              ContextAssembler (prompts + memory + retrieved docs, token-accounted)
```

Two LLM wrappers coexist:
- `ChatGoogleGenerativeAI` (LangChain) for agent/tool-calling/summarization
- `Gemini` (LlamaIndex) for ingestion query engine

## Must-know commands

| Command | What |
|---------|------|
| `make install` | pip install -e ".[dev,eval]" + pre-commit |
| `make serve` | uvicorn src.api.main:app --port 8000 (no Docker needed) |
| `make ingest` | `python scripts/ingest.py --dir data/raw` |
| `make test-unit` | `pytest tests/unit/ -v` |
| `make lint` | `ruff check src/ tests/ && mypy src/` |

## Vector store

Chroma configured as default. Auto-falls back to `PersistentClient(path="chroma/")` when the HTTP server at localhost:8001 is unreachable — no Docker required. Switch backend to Qdrant via `VECTOR_BACKEND=qdrant` in `.env`.

## Tests

- Unit tests in `tests/unit/` — fast, no external calls
- Integration tests in `tests/integration/` — require `GOOGLE_API_KEY` in `.env`, run with `-m integration`
- CI runs lint → unit tests only (no integration tests in CI)
- Fixtures in `tests/conftest.py`: `clean_state`, `blocked_state`, `sample_docs`, `mock_app`

## Config

Two sources merged at runtime:
- **`.env`** → Pydantic `Settings` (secrets, hosts, ports)
- **`configs/config.yaml`** → `dict` (models, thresholds, chunk sizes)

Import `settings` and `cfg` from `src.config` everywhere. Never read `os.environ` directly.

## Prompts

Markdown files in `prompts/`. Loaded by `load_prompt(name, version)` — searches `prompts/{name}_{version}.md`, `prompts/system/{name}_{version}.md`, etc. Bump `prompts.version` in `configs/config.yaml` to roll. Hot-reload with `make prompts-reload`.

## Graph

- `get_app()` compiles LangGraph with SQLite checkpointer (`data/checkpoints.db`)
- Flow: input_guardrail → agent ↔ tools (max 8 iterations) → output_guardrail → END
- Pass `thread_id` to continue a conversation; omit to start fresh
- Entity memory: JSON files in `data/memory/{thread_id}.json`, optional Fernet encryption
- Conversation summaries generated via Gemini when histories get long

## Evals

`evals/run_evals.py` — supports `--pipeline rag` (raw LlamaIndex) or `--pipeline agent` (full graph). Use `--limit N` for quick runs. Requires `pip install -e ".[eval]"`.

## Tooling quirks

- Ruff with ANN rules (missing type annotations) — `tests/` excluded
- mypy strict mode with pydantic plugin
- Pre-commit hooks: ruff (fix+format), mypy, trailing-whitespace, detect-private-key, check-added-large-files (max 1000KB)
- Token counting: tiktoken `cl100k_base` (~5% approximation for Gemini)
- Context assembler trims retrieved docs to fit `target_context_tokens` (default 8000)
- GitHub push protection scans for secrets — never commit real API keys in `.env.example`
- `data/raw/`, `data/processed/`, `data/memory/`, `chroma/`, `checkpoints.db*` are gitignored
