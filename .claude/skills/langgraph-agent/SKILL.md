---
name: langgraph-agent
description: >
  Use this skill whenever building agentic RAG systems or any multi-step graph-based workflows
  with LangGraph. Triggers for: "LangGraph", "StateGraph", "agentic RAG", "agent graph",
  "Plan-and-Execute", "Adaptive RAG", "CRAG", "node", "edge", "state", "route", "tool node",
  "graph", "subgraph", "agent loop", "classify question", "web fallback", "Tavily".
  Always read this skill before writing any LangGraph code — it defines the validated
  graph patterns, state design, loop protection, and Phoenix tracing integration.
---

# LangGraph — Agentic RAG

## Stack

| Component | Choice |
|-----------|--------|
| Graph framework | LangGraph (`StateGraph`) |
| LLM | `qwen2.5:7b` or `deepseek-r1:7b` via Ollama |
| Embeddings | `nomic-embed-text` (768 dim) or `bge-m3` (1024 dim) |
| Retrieval | EnsembleRetriever: Qdrant dense (k=10) + BM25 sparse (k=10), 50/50 |
| Web search | Tavily (`TavilySearchResults`) |
| Tracing | Phoenix (local, `http://localhost:6006`) |

## Validated Architecture: Adaptive RAG + Plan-and-Execute (SA3 SotA)

```
__start__
    ↓
classify_question          ← Adaptive RAG entry point
    │
    ├── 'external' ──────────────────────────────────┐
    │                                                ↓
    └── 'local' → plan                    crag_web_fallback
                    ↓                               ↓
             execute_step ←──┐                  generate → END
                    ↓        │ (more steps?)
             route_after_execute
                    ↓ (all done)
              synthesize → END
```

**Why Plan-and-Execute beats single-step agent:**
- Cross-document questions: Sub-queries split by company → no scorer confusion
- Complex reasoning: Intermediate results accumulate in `sub_results`
- Loop protection: natural termination via `current_step` counter (max 5)

## Standard Imports

```python
from typing import Annotated, Literal, Sequence, TypedDict
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_qdrant import QdrantVectorStore
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
```

## State Design

```python
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    question_type: str          # "local" | "external"
    sub_queries: list[str]      # Plan-and-Execute: sub-queries
    current_step: int           # Loop protection counter
    sub_results: list[str]      # Accumulated retrieval results
    final_answer: str
```

**Loop protection:** Always include a counter in state. Check in routing function.

```python
def route_after_execute(state: AgentState) -> Literal["execute_step", "synthesize"]:
    if state["current_step"] >= len(state["sub_queries"]) or state["current_step"] >= 5:
        return "synthesize"
    return "execute_step"
```

## Node Patterns

### classify_question node
```python
from pydantic import BaseModel, Field

class QuestionClassification(BaseModel):
    question_type: Literal["local", "external"] = Field(
        description="'local' if answerable from documents, 'external' if needs web search"
    )

def classify_question(state: AgentState) -> AgentState:
    structured_llm = llm.with_structured_output(QuestionClassification)
    prompt = f"""Classify this question:
- 'local': answerable from the document knowledge base
- 'external': requires current web information (news, prices, analyst opinions)

Question: {state['question']}"""
    result = structured_llm.invoke(prompt)
    return {**state, "question_type": result.question_type}
```

### plan node
```python
class Plan(BaseModel):
    sub_queries: list[str] = Field(description="2-4 sub-queries to answer the question")

def plan(state: AgentState) -> AgentState:
    structured_llm = llm.with_structured_output(Plan)
    prompt = f"""Break this question into 2-4 specific sub-queries for document retrieval.
Each sub-query should be self-contained and retrievable independently.

Question: {state['question']}"""
    result = structured_llm.invoke(prompt)
    return {**state, "sub_queries": result.sub_queries, "current_step": 0, "sub_results": []}
```

### execute_step node
```python
def execute_step(state: AgentState) -> AgentState:
    step = state["current_step"]
    sub_query = state["sub_queries"][step]

    docs = ensemble_retriever.invoke(sub_query)
    context = "\n\n".join(d.page_content for d in docs)

    sub_results = state["sub_results"] + [f"Sub-query {step+1}: {sub_query}\n{context}"]
    return {**state, "sub_results": sub_results, "current_step": step + 1}
```

### synthesize node
```python
def synthesize(state: AgentState) -> AgentState:
    all_context = "\n\n---\n\n".join(state["sub_results"])
    prompt = f"""Answer the original question based on the retrieved information.

Question: {state['question']}

Retrieved information:
{all_context}

Provide a comprehensive answer."""
    answer = (prompt_template | llm | StrOutputParser()).invoke({"context": all_context, "question": state["question"]})
    return {**state, "final_answer": answer}
```

## Graph Assembly

```python
from langgraph.graph import StateGraph, END

def build_graph():
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("classify_question", classify_question)
    graph.add_node("plan", plan)
    graph.add_node("execute_step", execute_step)
    graph.add_node("synthesize", synthesize)
    graph.add_node("crag_web_fallback", crag_web_fallback)
    graph.add_node("generate", generate)

    # Entry point
    graph.set_entry_point("classify_question")

    # Conditional routing after classification
    graph.add_conditional_edges(
        "classify_question",
        lambda s: s["question_type"],
        {"local": "plan", "external": "crag_web_fallback"},
    )

    # Local path
    graph.add_edge("plan", "execute_step")
    graph.add_conditional_edges(
        "execute_step",
        route_after_execute,
        {"execute_step": "execute_step", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)

    # External path
    graph.add_edge("crag_web_fallback", "generate")
    graph.add_edge("generate", END)

    return graph.compile(recursion_limit=10)

app = build_graph()
```

## EnsembleRetriever (Hybrid Dense + Sparse)

```python
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

def build_ensemble_retriever(docs: list, vector_store, k: int = 10):
    # Dense retriever (Qdrant)
    dense_retriever = vector_store.as_retriever(search_kwargs={"k": k})

    # Sparse retriever (BM25)
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = k

    # 50/50 ensemble
    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[0.5, 0.5],
    )
```

## Phoenix Tracing Setup

```python
import phoenix as px
from openinference.instrumentation.langchain import LangChainInstrumentor

# Start Phoenix (local, port 6006)
session = px.launch_app()

# Instrument LangChain/LangGraph
LangChainInstrumentor().instrument()

# Project naming convention: {project_base}_{model_tag}
LLM_MODEL = "qwen2.5:7b"
_model_tag = LLM_MODEL.replace(":", "_").replace(".", "_")
PHOENIX_PROJECT = f"my_project_{_model_tag}"

import os
os.environ["PHOENIX_PROJECT_NAME"] = PHOENIX_PROJECT

print(f"✓ Phoenix Tracing → http://localhost:6006")
print(f"  Project: {PHOENIX_PROJECT}")
```

Phoenix runs in `pa` env (same as notebooks) — no separate env needed.

## Known Pitfalls

| Issue | Fix |
|-------|-----|
| `ToolNode` + `tools_condition` | Plan-and-Execute eliminates the need for ToolNode entirely — `execute_step` calls retriever directly |
| Cross-document questions failing | Sub-queries per company in `plan` node — not single-shot retrieval |
| Graph infinite loop | Always include counter in state + `recursion_limit=10` in `compile()` |
| `simple_fact` regression with P&E | P&E adds overhead for trivial questions; consider `classify_question` routing to a direct-answer path for simple facts |
| `deepseek-r1` thinking tags in output | Strip `<think>...</think>` from output with regex before passing to judge |

```python
import re
def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
```
