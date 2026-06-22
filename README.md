# rag-agent

A production-shaped **knowledge-base RAG agent**: LlamaIndex handles ingestion and
retrieval, **LangGraph** sits on top as the orchestration layer (a tool-calling agent
loop with persistent memory), and a context-engineering harness gives you total
visibility into every token the model sees.

```
                    ┌──────────────────────────────────────────┐
   user ──▶ FastAPI │  auth (X-API-Key) · rate limit (slowapi)  │
                    └───────────────────┬──────────────────────┘
                                        ▼
                         ┌─────────── LangGraph ───────────┐
                         │   agent ──(tool calls?)──▶ tools │
                         │     ▲                         │   │
                         │     └──────── loop ◀──────────┘   │
                         └───────┬───────────────┬──────────┘
              context assembler  │               │  knowledge_base_search tool
            (prompts + memory +  │               ▼
             token accounting)   │       ┌──── LlamaIndex ────┐
                                 │       │ ingest · retrieve  │
              entity memory  ◀───┘       └─────────┬──────────┘
              + conv summary                       ▼
              (SQLite checkpoints)        Chroma (dev) │ Qdrant (prod)
```

## Stack

| Layer            | Choice                                                        |
|------------------|---------------------------------------------------------------|
| Knowledge base   | LlamaIndex (ingestion pipeline + query engine)                |
| Orchestration    | LangGraph (tool-calling agent, SQLite checkpointer)           |
| LLM              | Anthropic Claude (`claude-sonnet-4`)                          |
| Vector DB        | Chroma (dev) · Qdrant (prod) — switch via `VECTOR_BACKEND`    |
| Embeddings       | `BAAI/bge-small-en-v1.5` (local, no API cost)                 |
| Serving          | FastAPI + API-key auth + slowapi rate limiting                |
| Observability    | LangSmith tracing + structured token logging                 |
| Evaluation       | RAGAS (faithfulness, relevancy, recall, precision)           |

## Quick start

```bash
cd rag-agent
cp .env.example .env          # add your ANTHROPIC_API_KEY (and LANGSMITH_API_KEY)
make install                  # install deps + pre-commit hooks
make dev                      # start Chroma + Qdrant in Docker

# drop documents into data/raw/, then build the knowledge base
make ingest

make serve                    # FastAPI at http://localhost:8000
```

Call the API:

```bash
curl -s http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-local-key" \
  -d '{"message": "What is in the knowledge base?"}'
```

## Context engineering

Everything the model receives is assembled and logged by `src/core/context_assembler.py`.
Inspect it before any call:

```bash
make audit          # prints system prompt + retrieved docs + token breakdown
```

- **Prompts** live in `prompts/` as versioned `.md` files — never hardcoded. Bump
  `prompts.version` in `configs/config.yaml` to roll a new version.
- **Token accounting** runs before every LLM call (`src/core/token_counter.py`).
- **Memory** — durable facts in `src/memory/entity_memory.py`, rolling dialogue
  summaries in `src/memory/conversation.py`, raw history in LangGraph checkpoints.

## Layout

```
src/
├── config.py                # Pydantic settings (env) + YAML runtime config
├── core/                    # logging, prompts, tokens, context assembler, tracing, LI setup
├── ingestion/               # LlamaIndex ingestion pipeline
├── retrieval/               # LlamaIndex query engine
├── vectordb/                # chroma + qdrant stores + backend factory
├── tools/                   # agent tools (knowledge_base_search) + registry
├── memory/                  # entity memory + conversation summarization
├── graph/                   # LangGraph state, nodes, edges, assembly, checkpointer
└── api/                     # FastAPI app, routes, auth, schemas
prompts/  configs/  evals/  tests/  scripts/  notebooks/  docs/
```

## Commands

Run `make help` for the full list. Highlights: `make ingest`, `make serve`,
`make test`, `make lint`, `make eval`, `make audit`.

## Switching to production (Qdrant)

Set `VECTOR_BACKEND=qdrant` in `.env`, re-run `make ingest`, and the ingestion +
retrieval + tool layers transparently use Qdrant's hybrid search. No code changes.
