---
name: phoenix-tracing
description: >
  Use this skill whenever setting up observability, tracing, or debugging for LangChain or
  LangGraph applications. Triggers for: "Phoenix", "tracing", "observability", "trace",
  "span", "OpenTelemetry", "instrument", "what did the agent do", "debug agent",
  "LangChainInstrumentor", "arize", "phoenix project", "localhost:6006".
  Always read this skill before adding Phoenix tracing to any project — it covers
  setup, project naming conventions, LLM-as-Judge integration, and the env conflict with Chainlit.
---

# Phoenix Tracing & Observability

## What Phoenix Does

Phoenix (Arize) captures every LLM call, retrieval, and graph node execution as a **span**.
Accessible at `http://localhost:6006` — browse traces, inspect inputs/outputs, run evaluations.

Use Phoenix to:
- Debug why the agent made a wrong decision
- Inspect which sub-queries were generated
- See retrieval results per step
- Run LLM-as-Judge evaluations on collected traces

## Environment

Phoenix runs in the **`pa`** Conda env (same as notebooks).
**Do NOT run Phoenix from `pa-chainlit`** — opentelemetry conflict.

## Setup

```python
import phoenix as px
from openinference.instrumentation.langchain import LangChainInstrumentor

# Launch Phoenix server (opens http://localhost:6006)
session = px.launch_app()

# Instrument LangChain + LangGraph automatically
LangChainInstrumentor().instrument()

print(f"✓ Phoenix Tracing → {session.url}")
```

### Project Naming Convention

```python
import os

# Convention: {project_base}_{model_tag}
LLM_MODEL = "qwen2.5:7b"
_model_tag = LLM_MODEL.replace(":", "_").replace(".", "_")
PHOENIX_PROJECT = f"my_project_{_model_tag}"

os.environ["PHOENIX_PROJECT_NAME"] = PHOENIX_PROJECT
# Example result: "runningbot_qwen2_5_7b"
```

Use a separate Phoenix project per model variant — makes comparison easy.

## Programmatic Span Processor (alternative to launch_app)

```python
from phoenix.otel import register

tracer_provider = register(
    project_name=PHOENIX_PROJECT,
    endpoint="http://localhost:6006/v1/traces",
)
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
```

## LLM-as-Judge via Phoenix Evals

See `rag-evaluation/SKILL.md` for the full LLM-as-Judge pattern.
Phoenix provides the `ClassificationEvaluator` and `evaluate_dataframe` wrappers.

```python
from phoenix.evals import LLM, ClassificationEvaluator, evaluate_dataframe

judge_llm = LLM(
    provider="openai",
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"],
)
```

## Collecting Traces for Evaluation

```python
import phoenix as px
import pandas as pd

# After running the graph on test questions, collect spans from Phoenix
client = px.Client()
spans_df = client.get_spans_dataframe(project_name=PHOENIX_PROJECT)

# Filter to LLM spans only
llm_spans = spans_df[spans_df["span_kind"] == "LLM"]

# Build eval dataframe from spans
eval_df = pd.DataFrame({
    "question": spans_df["input.value"],
    "answer": spans_df["output.value"],
    "context": spans_df["retrieval.documents"],
})
```

## Chainlit + Phoenix Conflict

Phoenix uses OpenTelemetry — same as Chainlit.
Running both in the same process causes tracer conflicts.

**Solution:** Phoenix tracing is for **notebooks only** (`pa` env).
The Chainlit app (`pa-chainlit` env) does NOT use Phoenix tracing.

## Common Issues

| Issue | Fix |
|-------|-----|
| `localhost:6006` not reachable | Run `px.launch_app()` in notebook first |
| Spans missing after graph run | Ensure `LangChainInstrumentor().instrument()` called BEFORE graph execution |
| Multiple tracers conflict | Only call `register` or `launch_app` once per kernel session |
| `AuthlibDeprecationWarning` | Harmless — authlib version mismatch, ignore |
| Chainlit opentelemetry conflict | Keep Phoenix in `pa` env, Chainlit in `pa-chainlit` env |
