"""
Generate rag-agent-slides.pptx from the deck content (offline, no browser needed).

Usage: python docs/build_pptx.py [output_path]
Default output: ~/rag-agent-slides.pptx
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

# ---- theme ----------------------------------------------------------------
BG = RGBColor(0xFB, 0xFB, 0xFD)
HEAD = RGBColor(0x2B, 0x5F, 0xB3)
DARK = RGBColor(0x22, 0x26, 0x2C)
GRAY = RGBColor(0x55, 0x5A, 0x62)
ACCENT = RGBColor(0x1F, 0x7A, 0x4D)
MONO_BG = RGBColor(0xEE, 0xEE, 0xF6)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def _bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG


def _box(slide, left, top, width, height):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tb.text_frame.word_wrap = True
    return tb


def title_slide(title: str, subtitle: str, footer: str = "") -> None:
    s = prs.slides.add_slide(BLANK)
    _bg(s)
    tb = _box(s, Inches(0.9), Inches(2.4), Inches(11.5), Inches(2.0))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.size = Pt(54)
    r.font.bold = True
    r.font.color.rgb = HEAD
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = subtitle
    r2.font.size = Pt(24)
    r2.font.color.rgb = DARK
    if footer:
        fb = _box(s, Inches(0.9), Inches(5.0), Inches(11.5), Inches(1.2))
        fp = fb.text_frame.paragraphs[0]
        fp.alignment = PP_ALIGN.CENTER
        fr = fp.add_run()
        fr.text = footer
        fr.font.size = Pt(18)
        fr.font.italic = True
        fr.font.color.rgb = GRAY


def section_slide(title: str, lines: list[str]) -> None:
    s = prs.slides.add_slide(BLANK)
    _bg(s)
    tb = _box(s, Inches(0.9), Inches(2.2), Inches(11.5), Inches(3.0))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.size = Pt(46)
    r.font.bold = True
    r.font.color.rgb = HEAD
    for line in lines:
        lp = tf.add_paragraph()
        lp.alignment = PP_ALIGN.CENTER
        lr = lp.add_run()
        lr.text = line
        lr.font.size = Pt(22)
        lr.font.color.rgb = DARK


def _add_title(slide, title: str):
    tb = _box(slide, Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.95))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = HEAD
    return tb


def bullet_slide(title: str, bullets: list, foot: str | None = None) -> None:
    """bullets: list of (text, level) or str (level 0)."""
    s = prs.slides.add_slide(BLANK)
    _bg(s)
    _add_title(s, title)
    tb = _box(s, Inches(0.7), Inches(1.5), Inches(11.9), Inches(5.4))
    tf = tb.text_frame
    first = True
    for item in bullets:
        text, level = item if isinstance(item, tuple) else (item, 0)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level
        p.space_after = Pt(7)
        bold = text.startswith("**") and text.endswith("**")
        clean = text.strip("*")
        r = p.add_run()
        r.text = ("• " if level == 0 else "– ") + clean
        r.font.size = Pt(22 - 2 * level)
        r.font.bold = bold
        r.font.color.rgb = DARK if level == 0 else GRAY
    if foot:
        fb = _box(s, Inches(0.7), Inches(6.6), Inches(11.9), Inches(0.7))
        fp = fb.text_frame.paragraphs[0]
        fr = fp.add_run()
        fr.text = foot
        fr.font.size = Pt(18)
        fr.font.italic = True
        fr.font.color.rgb = ACCENT


def mono_slide(title: str, code: str, note: str | None = None) -> None:
    s = prs.slides.add_slide(BLANK)
    _bg(s)
    _add_title(s, title)
    box = s.shapes.add_textbox(Inches(0.7), Inches(1.5), Inches(11.9), Inches(5.0))
    box.fill.solid()
    box.fill.fore_color.rgb = MONO_BG
    box.line.color.rgb = RGBColor(0xCB, 0xCB, 0xDD)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.25)
    tf.margin_top = Inches(0.2)
    first = True
    for line in code.split("\n"):
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        r = p.add_run()
        r.text = line if line else " "
        r.font.name = "DejaVu Sans Mono"
        r.font.size = Pt(15)
        r.font.color.rgb = DARK
    if note:
        nb = _box(s, Inches(0.7), Inches(6.65), Inches(11.9), Inches(0.7))
        nr = nb.text_frame.paragraphs[0].add_run()
        nr.text = note
        nr.font.size = Pt(18)
        nr.font.italic = True
        nr.font.color.rgb = ACCENT


def table_slide(title: str, headers: list[str], rows: list[list[str]],
                foot: str | None = None) -> None:
    s = prs.slides.add_slide(BLANK)
    _bg(s)
    _add_title(s, title)
    nrows, ncols = len(rows) + 1, len(headers)
    top = Inches(1.6)
    height = Inches(min(5.0, 0.55 * nrows))
    gtable = s.shapes.add_table(nrows, ncols, Inches(0.7), top, Inches(11.9), height).table
    for c, h in enumerate(headers):
        cell = gtable.cell(0, c)
        cell.text = h
        para = cell.text_frame.paragraphs[0]
        para.runs[0].font.size = Pt(18)
        para.runs[0].font.bold = True
        para.runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        cell.fill.solid()
        cell.fill.fore_color.rgb = HEAD
    for r_i, row in enumerate(rows, start=1):
        for c_i, val in enumerate(row):
            cell = gtable.cell(r_i, c_i)
            cell.text = val
            run = cell.text_frame.paragraphs[0].runs[0]
            run.font.size = Pt(16)
            run.font.color.rgb = DARK
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r_i % 2 else RGBColor(0xEF, 0xF1, 0xF8)
    if foot:
        fb = _box(s, Inches(0.7), Inches(6.7), Inches(11.9), Inches(0.6))
        fr = fb.text_frame.paragraphs[0].add_run()
        fr.text = foot
        fr.font.size = Pt(17)
        fr.font.italic = True
        fr.font.color.rgb = ACCENT


# ---- slides ---------------------------------------------------------------
title_slide(
    "rag-agent",
    "A knowledge-base RAG agent  ·  LlamaIndex + LangGraph + Claude",
    "Concepts and the order to build them in.",
)

bullet_slide("What we are building", [
    "A question-answering agent that only speaks from your documents.",
    "**Ingest** your docs into a searchable knowledge base",
    "An **agent** decides when to search, reads results, and answers",
    "Every answer is **grounded** (cited) and **token-accounted**",
    "It **remembers** across turns and is **served** behind an API",
], foot="The model sees exactly the context you designed — nothing more, nothing less.")

mono_slide("The architecture, one picture", """   user --> FastAPI   (auth . rate limit)
                |
                v
        +----- LangGraph -----+        <- ORCHESTRATION
        |  agent  <->  tools  |
        +----+-----------+----+
  context    |           |  knowledge_base_search
  assembler  |           v
  (prompts   |    +-- LlamaIndex --+         <- KNOWLEDGE BASE
   memory    |    | ingest/retrieve|
   tokens)   |    +-------+--------+
             v            v
      entity memory   Chroma (dev) / Qdrant (prod)
      + checkpoints""")

table_slide("Four layers to keep straight",
    ["Layer", "Job", "Lives in"],
    [
        ["Foundations", "config, logging, errors", "src/config.py, src/core/"],
        ["Knowledge base", "ingest + retrieve docs", "ingestion/, retrieval/, vectordb/"],
        ["Orchestration", "decide, call tools, remember", "graph/, tools/, memory/"],
        ["Serving", "expose it safely", "src/api/"],
    ],
    foot="Cross-cutting: context engineering + observability + evals.")

section_slide("Where to start", [
    "Build bottom-up, following the dependency arrows.",
    "",
    "You can't orchestrate what you can't retrieve.",
    "You can't retrieve what you haven't ingested.",
    "You can't ingest without config.",
])

bullet_slide("Build order at a glance", [
    "**1. Foundations** — config, settings, logging",
    "**2. Context-engineering core** — prompts, token counting, assembler",
    "**3. Knowledge base** — vector store -> ingestion -> retrieval",
    "**4. Tools** — wrap retrieval as an agent tool",
    "**5. Memory** — entity facts + conversation summary",
    "**6. Orchestration** — LangGraph state -> nodes -> edges -> graph",
    "**7. Serving** — FastAPI + auth + rate limiting",
    "**8. Observability & evals** — tracing + RAGAS",
    "**9. Ops** — Docker, CI, Makefile",
], foot="Each step only depends on the ones above it.")

bullet_slide("Step 1 — Foundations (do this first)", [
    "**Why first:** every other module imports it.",
    ("src/config.py — Pydantic Settings (.env) + YAML runtime config", 1),
    ("one source of truth; never read os.environ directly", 2),
    ("src/core/logging.py — structured logs (structlog), JSON in prod", 1),
    ("src/core/exceptions.py — typed error hierarchy", 1),
    "Outcome: any module can boot, read settings, and log consistently.",
])

bullet_slide("Step 2 — Context-engineering core", [
    "**Why second:** the discipline every LLM call obeys — build it before any model call.",
    ("prompt_manager.py — load versioned prompts from prompts/*.md (never hardcode)", 1),
    ("token_counter.py — count tokens before every call", 1),
    ("context_assembler.py — assemble + log every block the model will see", 1),
    "Run `make audit` to print the exact context + token breakdown.",
], foot="Total visibility into what the model receives.")

bullet_slide("Concept: context engineering", [
    "The model's answer is only as good as what you put in the window.",
    "The ContextAssembler builds one object from labeled blocks:",
    ("system prompt + retrieved docs + entity memory", 1),
    ("+ conversation summary + user message", 1),
    "...and logs the token cost of each block, warns when you blow the budget.",
], foot="If you can't see the context, you can't engineer it.")

bullet_slide("Step 3 — Knowledge base (LlamaIndex)", [
    "Build in this sub-order:",
    "**1.** vectordb/factory.py — pick Chroma (dev) or Qdrant (prod) from one env var",
    "**2.** ingestion/llamaindex_pipeline.py — Load -> Chunk -> Enrich -> Embed -> Store",
    "**3.** retrieval/llamaindex_retriever.py — query engine with similarity filtering",
    "Run `make ingest`:  data/raw/  -->  vector store",
], foot="Outcome: kb_search('...') returns grounded answers + source chunks.")

table_slide("Concept: RAG & the ingestion pipeline",
    ["Stage", "What happens", "Tunable in config.yaml"],
    [
        ["Chunk", "split into ~512-token pieces", "chunk_size, chunk_overlap"],
        ["Enrich", "add titles for better recall", "extract_titles"],
        ["Embed", "text -> vector (local model)", "embeddings.model"],
        ["Store", "write to vector DB", "VECTOR_BACKEND"],
    ],
    foot="RAG = Retrieval-Augmented Generation: fetch relevant text, then generate from it.")

mono_slide("Concept: vector DB swap (dev -> prod)", """VECTOR_BACKEND=chroma   # local dev: simple, in-Docker
VECTOR_BACKEND=qdrant   # prod: fast, native hybrid (dense + sparse) search

# Ingestion, retrieval, and the agent tool all call get_vector_store()
# They never know which backend they are talking to.""",
    note="Lesson: isolate infrastructure choices behind one seam.")

bullet_slide("Step 4 — Tools", [
    "Wrap retrieval as a tool the agent can choose to call.",
    ("tools/knowledge_base.py — knowledge_base_search (a LangChain @tool)", 1),
    ("tools/registry.py — one list the agent binds to; add tools here", 1),
    "TOOLS = [knowledge_base_search]   # extend: calculator, web_search, ...",
], foot="Outcome: the agent has a verb, not just a vector store.")

table_slide("Step 5 — Memory",
    ["Type", "What it holds", "Where"],
    [
        ["Entity", "durable facts ('prefers Python')", "memory/entity_memory.py"],
        ["Summary", "rolling gist of the dialogue", "memory/conversation.py"],
        ["Checkpoints", "raw message history per thread", "LangGraph SQLite"],
    ],
    foot="Summaries keep long chats inside the token budget — inject the gist, not the transcript.")

bullet_slide("Step 6 — Orchestration (LangGraph)", [
    "The brain. Build in dependency order:",
    "**1.** state.py — the TypedDict that flows through every node",
    "**2.** nodes.py — agent_node (reason/answer) + tool_node (execute)",
    "**3.** edges.py — should_continue (loop or finish?)",
    "**4.** graph.py — wire it up + SQLite checkpointer",
    "agent --(wants a tool?)--> tools --> agent --> ... --> END",
], foot="Outcome: a stateful, resumable, tool-calling agent.")

mono_slide("Concept: the agent loop (ReAct-style)", """        +------------------------------+
        v                              |
   [ agent_node ]                      |
   reason about the task               |
        |                              |
   tool calls? --yes--> [ tool_node ] -+   run tool, feed results back
        | no
        v
   final answer --> END

 - State carries messages, memory, sources, iteration count
 - Checkpointer persists state -> resume by thread_id
 - Iteration cap prevents infinite loops""")

bullet_slide("Step 7 — Serving (FastAPI)", [
    "Now expose it — safely.",
    ("api/main.py — app, lifespan startup (logging, tracing, LlamaIndex)", 1),
    ("api/routes.py — /chat, /ingest, /health", 1),
    ("api/auth.py — X-API-Key header check", 1),
    ("rate limiting via slowapi", 1),
    "curl /chat -H 'X-API-Key: dev-local-key' -d '{\"message\":\"...\"}'",
], foot="Outcome: a guarded HTTP surface over the agent.")

table_slide("Step 8 — Observability & evals",
    ["Metric (RAGAS)", "Question it answers"],
    [
        ["faithfulness", "Is the answer grounded in retrieved text?"],
        ["answer_relevancy", "Does it address the question?"],
        ["context_recall", "Did we retrieve the right docs?"],
        ["context_precision", "Is retrieval high signal-to-noise?"],
    ],
    foot="LangSmith traces every step; tokens are logged before each call.")

bullet_slide("Step 9 — Ops glue", [
    "The 'make it runnable for everyone' layer.",
    ("Makefile — install . dev . ingest . serve . test . lint . eval . audit", 1),
    ("docker-compose.yml — Chroma + Qdrant in one command", 1),
    ("Dockerfile — containerized API", 1),
    (".github/workflows/ci.yml — lint + unit tests on every push", 1),
    (".pre-commit-config.yaml — ruff + mypy before every commit", 1),
], foot="Outcome: make install && make dev and you're running.")

mono_slide("The full demo flow", """cp .env.example .env     # 1. add ANTHROPIC_API_KEY
make install             # 2. deps + hooks
make dev                 # 3. vector DBs up
# drop files in data/raw/
make ingest              # 4. build the knowledge base
make serve               # 5. agent live on :8000
make audit               # 6. inspect the context
make eval                # 7. score quality""")

bullet_slide("Mental model to take away", [
    "**Bottom-up:** config -> context core -> KB -> tools -> memory -> graph -> API",
    "**One seam per infra choice:** swap vector DB / LLM / prompt version freely",
    "**See everything:** prompts are files, tokens are counted, context is logged",
    "**Ground everything:** the agent answers from documents, with citations",
    "**Measure everything:** tracing + RAGAS close the loop",
])

title_slide("Questions?", "make help lists every command  ·  docs/slides.md is this deck",
            "Start at Step 1. Don't skip the foundations.")

# ---- save -----------------------------------------------------------------
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "rag-agent-slides.pptx"
prs.save(str(out))
print(f"Saved {len(prs.slides._sldIdLst)} slides -> {out}")
