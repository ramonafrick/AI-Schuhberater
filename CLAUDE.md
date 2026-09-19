# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**RunningBot** is an AI-powered chatbot for personalized running shoe recommendations in the Swiss market. Final product: a **Gradio app** (`app_gradio.py`, 3 tabs) driven by a LangGraph supervisor multi-agent (Agent05) plus a CLIP-based Shoe Brand Agent with HITL active learning. Development history (Chainlit prototypes → Agent01–05) lives in `Notebooks/`.

## Running the Application

```bash
# App (local conda env with vision stack — has matplotlib/torch/transformers)
conda run -n pa-gradio python app_gradio.py    # → http://localhost:8092

# Notebooks 01–12 + evaluation
conda run -n pa jupyter notebook

# Fresh setup from scratch
pip install -r requirements.txt -r requirements-notebooks.txt
```

Ollama models required: `qwen3:latest` (LLM), `bge-m3` (embeddings, 1024 dim), `llava:7b` (VLM).
`app_gradio.py` sets `OLLAMA_HOST` via dynamic WSL2→Windows host IP detection (`_get_win_ip()`).

## Architecture

```
app_gradio.py                Gradio UI (3 tabs), entry point
├── gradio_bot.py            GradioRunningBot — conversation logic, profile panel
│   ├── agent_graph.py       LangGraph: supervisor + FAQ/Rec subgraphs
│   ├── retriever.py         EnsembleRetriever (dense bge-m3 + BM25, 50/50)
│   ├── enrichment.py        Tavily price enrichment, link verification (HTTP HEAD)
│   └── web_tools.py         FastMCP server: search_running_shoes, get_current_prices
├── prompts.py               All prompt templates, scoring logic, dialogue rules
├── themes.py                Gradio theming
└── shoe_brand_agent.py      HITL active-learning graph (interrupt/Command)
    └── shoe_brand_classifier.py → shoe_brand_store.py (sqlite-vec) + shoe_brand_vlm.py (llava)
```

**Agent05 flow:** `Supervisor → FAQ subgraph | Rec subgraph | Off-topic node`.
Rec subgraph: retrieve → draft → price_enrich (Tavily) → verify_links → generate_final.

**Shoe Brand Agent flow:** `node_classify (CLIP → sqlite-vec, fallback llava:7b) → node_hitl (interrupt()) → node_store`. Requires compiled graph with `checkpointer` (HITL).

## Key Configuration (app_gradio.py)

| Parameter | Value |
|-----------|-------|
| LLM | `qwen3:latest` via Ollama |
| Embeddings | `bge-m3` (1024 dim) |
| Qdrant | `data/qdrant_agent/`, collection `runningbot_agent` (auto-built on first start) |
| Docs cache | `data/docs_cache.pkl` (created by Notebook 01 — **not in git**) |
| Chunking | size 800, overlap 100 |
| Top-k | 10 |
| Min recommendation score | 9 |
| Port | 8092 |

## Data & Legal Constraints (public repo!)

This repo is public (github.com/ramonafrick/AI-Schuhberater). **Never commit:**
- `data/docs_cache.pkl`, `data/qdrant_*/`, `data/02_baseline.json` — contain scraped Wikipedia/lauftipps.ch full texts (copyright; loaded locally at runtime via Notebook 01)
- `data/input/` (test images of unknown provenance), `data/shoe_brands.db`, `archive/`, `wandb/`, `.env`, `*.pdf`
- All covered by `.gitignore` — do not weaken those rules.

`data/products.json` is public: self-authored product facts with disclaimer in README.
Notebook outputs must not contain scraped source texts — strip outputs if a notebook prints retrieved chunks.

## Environment

- **OS:** WSL2 Ubuntu 24.04 · **Python:** 3.11 · conda (`conda run -n <env> <cmd>`, never `conda activate` in scripts)
- **Local conda envs:** `pa-gradio` (app: gradio, torch, transformers, sqlite-vec, matplotlib) · `pa` (notebooks 01–12, evaluation: wandb, ragas, openai, phoenix)
- **Secrets:** `.env` in repo root (see `.env.example`) — `TAVILY_API_KEY` required for price search; `OPENAI_API_KEY`/`WANDB_API_KEY` only for evaluation notebooks

## Evaluation

- **Goldstandard:** `data/goldstandard/goldstandard_laufschuh.jsonl` — 28 questions, 6 categories. Metrics: Precision@k, Recall@k, NDCG@k; primary metric **Recall@k**.
- **Silver standard:** `data/silberstandard/` — 25 single-turn + 5 multi-turn, LLM-as-Judge (gpt-4o-mini/gpt-4o).
- **NDCG bug fix:** IDCG must use `min(int(sum(relevance_flags)), k)` — NOT `min(len(relevant_sources), k)` (else NDCG > 1.0).
- **Re-run sequence after changing `products.json` or goldstandard:** Notebook 01 → 02 → (update BASELINE in) 03 → 04 (optional, costs OpenAI credits).

## Gotchas

- Always `atexit.register(client.close)` on `QdrantClient` (lock-file errors on re-run); `gradio_bot.py` also removes stale `.lock` files at startup.
- Very short texts can hang Ollama embeddings.
- `langchain_tavily` preferred over `langchain_community.tools.tavily_search` (retriever.py has try/except fallback).
- HITL graphs need a checkpointer; `MemorySaver` is dev-only.
- Small local models need explicit instructions — ambiguity fails silently.

## Skills

Project skills live in `.claude/skills/` (langgraph-agent, langchain-rag, rag-evaluation, phoenix-tracing, python-notebooks, code-quality, chainlit-app for the archived prototypes). Read the relevant skill before touching the corresponding subsystem.

## AI Assistance Disclaimer

Teile dieser Implementierung wurden mit Unterstützung von Claude (Anthropic) entwickelt. Sämtlicher Code wurde kritisch geprüft, verstanden und an die Aufgabenstellung angepasst.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
