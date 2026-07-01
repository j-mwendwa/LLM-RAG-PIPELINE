---
marp: true
title: rag-agent — Concepts & Build Order
author: rag-agent
paginate: true
theme: default
class: lead
backgroundColor: #fbfbfd
style: |
  section { font-size: 26px; }
  section.lead h1 { font-size: 54px; }
  code { background: #eef; padding: 1px 5px; border-radius: 4px; }
  pre { font-size: 18px; }
  h2 { color: #2b5fb3; }
  table { font-size: 22px; }
  .small { font-size: 20px; }
---

<!-- _class: lead -->

# rag-agent

### A knowledge-base RAG agent
**LlamaIndex** (retrieval) · **LangGraph** (orchestration) · **Gemini** (reasoning)

A walkthrough of the concepts **and the order to build them in.**

---

## What we are building

A question-answering agent that **only speaks from your documents.**

- **Ingest** your docs → searchable knowledge base
- An **agent** decides when to search, reads results, and answers
- Every answer is **grounded** (cited) and **token-accounted**
- It **remembers** across turns and is **served** behind an API

> The whole point: the model sees *exactly* the context you designed — nothing more, nothing less.

---

## The architecture, one picture

```
   user ─▶ FastAPI  (auth · rate limit)
                │
                ▼
        ┌──── LangGraph ────┐        ← ORCHESTRATION
        │ agent ⇄ tools loop │
        └───┬────────────┬───┘
  context   │            │  knowledge_base_search
  assembler │            ▼
  (prompts  │     ┌── LlamaIndex ──┐  ← KNOWLEDGE BASE
   memory   │     │ ingest·retrieve │
   tokens)  │     └────────┬────────┘
            ▼              ▼
     entity memory   Chroma (dev) / Qdrant (prod)
     + checkpoints
```

---

## Four layers to keep straight

| Layer | Job | Lives in |
|-------|-----|----------|
| **Foundations** | config, logging, errors | `src/config.py`, `src/core/` |
| **Knowledge base** | ingest + retrieve docs | `src/ingestion/`, `src/retrieval/`, `src/vectordb/` |
| **Orchestration** | decide, call tools, remember | `src/graph/`, `src/tools/`, `src/memory/` |
| **Serving** | expose it safely | `src/api/` |

**Cross-cutting:** context engineering (prompts, tokens, assembly) + observability + evals.

---

<!-- _class: lead -->

# Where to start

### Build **bottom-up**, following the dependency arrows.

You can't orchestrate what you can't retrieve.
You can't retrieve what you haven't ingested.
You can't ingest without config.

---

## Build order at a glance

1. **Foundations** — config, settings, logging
2. **Context-engineering core** — prompts, token counting, context assembler
3. **Knowledge base** — vector store → ingestion → retrieval
4. **Tools** — wrap retrieval as an agent tool
5. **Memory** — entity facts + conversation summary
6. **Orchestration** — LangGraph state → nodes → edges → graph
7. **Serving** — FastAPI + auth + rate limiting
8. **Observability & evals** — tracing + RAGAS
9. **Ops** — Docker, CI, Makefile

> Each step only depends on the ones above it.

---

## Step 1 — Foundations (do this first)

**Why first:** every other module imports it.

- `src/config.py` — Pydantic `Settings` (from `.env`) + YAML runtime config
  - one source of truth; never read `os.environ` directly
- `src/core/logging.py` — structured logs (`structlog`), JSON in prod
- `src/core/exceptions.py` — typed error hierarchy

```python
from src.config import settings, cfg   # the only way to read config
```

🎯 Outcome: any module can boot, read settings, and log consistently.

---

## Step 2 — Context-engineering core

**Why second:** this is the *discipline* every LLM call obeys. Build it before any model call exists.

- `prompt_manager.py` — load **versioned** prompts from `prompts/*.md` (never hardcode)
- `token_counter.py` — count tokens **before** every call
- `context_assembler.py` — assemble + **log** every block the model will see

```bash
make audit   # prints the exact context + token breakdown
```

🎯 Outcome: total visibility into what the model receives.

---

## Concept: context engineering

The model's answer is only as good as **what you put in the window.**

The `ContextAssembler` builds one object from labeled blocks:

```
system prompt  +  retrieved docs  +  entity memory
              +  conversation summary  +  user message
```

…and logs the **token cost of each block**, warns when you blow the budget.

> If you can't see the context, you can't engineer it.

---

## Step 3 — Knowledge base (LlamaIndex)

Build in this sub-order:

1. `vectordb/factory.py` — pick Chroma (dev) or Qdrant (prod) from one env var
2. `ingestion/llamaindex_pipeline.py` — **Load → Chunk → Enrich → Embed → Store**
3. `retrieval/llamaindex_retriever.py` — query engine with similarity filtering

```bash
make ingest   # data/raw/  ──▶  vector store
```

🎯 Outcome: `kb_search("...")` returns grounded answers + source chunks.

---

## Concept: RAG & the ingestion pipeline

**RAG** = Retrieval-Augmented Generation: fetch relevant text, then generate from it.

The pipeline turns messy docs into retrievable **nodes**:

| Stage | What happens | Tunable in `config.yaml` |
|-------|--------------|--------------------------|
| Chunk | split into ~512-token pieces | `chunk_size`, `chunk_overlap` |
| Enrich | add titles for better recall | `extract_titles` |
| Embed | text → vector (local model) | `embeddings.model` |
| Store | write to vector DB | `VECTOR_BACKEND` |

---

## Concept: vector DB swap (dev → prod)

One env var, **zero code change**, thanks to the factory:

```
VECTOR_BACKEND=chroma   # local dev: simple, in-Docker
VECTOR_BACKEND=qdrant   # prod: fast, native hybrid (dense + sparse) search
```

Ingestion, retrieval, and the agent tool all call `get_vector_store()` —
they never know which backend they're talking to.

🎯 Lesson: **isolate infrastructure choices behind one seam.**

---

## Step 4 — Tools

Wrap retrieval as a tool the agent can *choose* to call.

- `tools/knowledge_base.py` — `knowledge_base_search` (a LangChain `@tool`)
- `tools/registry.py` — one list the agent binds to; add tools here

```python
TOOLS = [knowledge_base_search]   # extend: calculator, web_search, ...
```

🎯 Outcome: the agent has a verb, not just a vector store.

---

## Step 5 — Memory

Three kinds of memory, three jobs:

| Type | What it holds | Where |
|------|---------------|-------|
| **Entity** | durable facts ("user prefers Python") | `memory/entity_memory.py` |
| **Summary** | rolling gist of the dialogue | `memory/conversation.py` |
| **Checkpoints** | raw message history per thread | LangGraph SQLite |

> Summaries keep long chats inside the token budget — you inject the gist, not the transcript.

---

## Step 6 — Orchestration (LangGraph)

The brain. Build in dependency order:

1. `state.py` — the `TypedDict` that flows through every node
2. `nodes.py` — `agent_node` (reason/answer) + `tool_node` (execute)
3. `edges.py` — `should_continue` (loop or finish?)
4. `graph.py` — wire it up + SQLite checkpointer

```
agent ──(wants a tool?)──▶ tools ──▶ agent ──▶ … ──▶ END
```

🎯 Outcome: a stateful, resumable, tool-calling agent.

---

## Concept: the agent loop (ReAct-style)

```
        ┌──────────────────────────────┐
        ▼                              │
   [ agent_node ]                      │
   reason about the task               │
        │                              │
   tool calls? ──yes──▶ [ tool_node ] ─┘   run the tool, feed results back
        │ no
        ▼
   final answer ──▶ END
```

- **State** carries messages, memory, sources, iteration count
- **Checkpointer** persists state → conversations resume by `thread_id`
- **Iteration cap** prevents infinite loops

---

## Step 7 — Serving (FastAPI)

Now expose it — safely.

- `api/main.py` — app, lifespan startup (logging, tracing, LlamaIndex)
- `api/routes.py` — `/chat`, `/ingest`, `/health`
- `api/auth.py` — `X-API-Key` header check
- rate limiting via `slowapi`

```bash
curl /chat -H "X-API-Key: dev-local-key" -d '{"message":"..."}'
```

🎯 Outcome: a guarded HTTP surface over the agent.

---

## Step 8 — Observability & evals

You can't improve what you can't measure.

- **LangSmith** (`core/tracing.py`) — trace every graph step + LLM call
- **Token logging** — emitted before each call, built into the assembler
- **RAGAS** (`evals/run_evals.py`) — score the RAG quality:

| Metric | Question it answers |
|--------|--------------------|
| faithfulness | Is the answer grounded in retrieved text? |
| answer_relevancy | Does it address the question? |
| context_recall | Did we retrieve the right docs? |
| context_precision | Is retrieval high signal-to-noise? |

---

## Step 9 — Ops glue

The "make it runnable for everyone" layer.

- `Makefile` — `install · dev · ingest · serve · test · lint · eval · audit`
- `docker-compose.yml` — Chroma + Qdrant in one command
- `Dockerfile` — containerized API
- `.github/workflows/ci.yml` — lint + unit tests on every push
- `.pre-commit-config.yaml` — ruff + mypy before every commit

🎯 Outcome: `make install && make dev` and you're running.

---

## The full demo flow

```bash
cp .env.example .env     # 1. add GOOGLE_API_KEY
make install             # 2. deps + hooks
make dev                 # 3. vector DBs up
# drop files in data/raw/
make ingest              # 4. build the knowledge base
make serve               # 5. agent live on :8000
make audit               # 6. inspect the context
make eval                # 7. score quality
```

---

## Mental model to take away

- **Bottom-up:** config → context core → KB → tools → memory → graph → API
- **One seam per infra choice:** swap vector DB / LLM / prompt version freely
- **See everything:** prompts are files, tokens are counted, context is logged
- **Ground everything:** the agent answers from documents, with citations
- **Measure everything:** tracing + RAGAS close the loop

---

<!-- _class: lead -->

# Questions?

`make help` lists every command ·  `docs/slides.md` is this deck

**Start at Step 1. Don't skip the foundations.**
