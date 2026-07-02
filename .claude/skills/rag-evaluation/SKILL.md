---
name: rag-evaluation
description: >
  Use this skill whenever evaluating a RAG system's retrieval or generation quality.
  Triggers for: "evaluate RAG", "Precision@k", "Recall@k", "NDCG", "RAGAS", "goldstandard",
  "gold standard", "silver standard", "LLM-as-Judge", "metrics", "faithfulness",
  "answer relevancy", "retrieval metrics", "RAG evaluation", "baseline metrics",
  "re-run sequence", "Phoenix evals", "evaluate agent". Always read this skill before
  writing any evaluation code — it defines the correct metric implementations, the NDCG bug
  fix, LLM-as-Judge patterns, and the mandatory re-run sequence after data changes.
---

# RAG Evaluation

## Primary Metric Choice

**Use Recall@k as primary metric for recommendation chatbots.**

Reasoning: It is more important to surface ALL relevant options than to rank them perfectly.
NDCG is secondary — useful for ranking quality analysis but not the decision metric.

Reference: Zhai Chapter 9; Chip Huyen *AI Engineering*

## Retrieval Metrics — Correct Implementations

```python
import numpy as np
from typing import List

def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of top-k retrieved docs that are relevant."""
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc in retrieved_k if doc in relevant)
    return hits / k if k > 0 else 0.0

def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of all relevant docs found in top-k."""
    if not relevant:
        return 0.0
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc in retrieved_k if doc in relevant)
    return hits / len(relevant)

def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at k.

    ⚠️  KNOWN BUG (fixed here):
    IDCG must use `min(int(sum(relevance_flags)), k)` 
    NOT `min(len(relevant), k)` — the latter causes NDCG > 1.0
    when len(relevant) > actual retrieved relevant count.
    """
    retrieved_k = retrieved[:k]
    relevance_flags = [1.0 if doc in relevant else 0.0 for doc in retrieved_k]

    # DCG
    dcg = sum(
        rel / np.log2(i + 2)
        for i, rel in enumerate(relevance_flags)
    )

    # IDCG — use actual number of relevant docs retrieved, NOT total relevant
    n_relevant_retrieved = int(sum(relevance_flags))
    ideal_k = min(n_relevant_retrieved, k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_k))

    return dcg / idcg if idcg > 0 else 0.0
```

## Goldstandard Format

```python
# goldstandard.json — list of question/answer/sources triples
[
    {
        "question": "Welcher Schuh eignet sich für Overpronation auf Asphalt?",
        "answer": "ASICS GT-2000 13",
        "relevant_sources": ["ASICS GT-2000 13", "ASICS Gel-Kayano 31"]
    },
    ...
]
```

**25 questions across 6 base categories:**
`BIO`, `GENDER`, `PATH`, `SCHUH`, `STIL`, `TRAINING`

## Evaluation Loop

```python
import json
from pathlib import Path

def evaluate_retrieval(
    retriever,
    goldstandard_path: str,
    k: int,
) -> dict:
    with open(goldstandard_path, encoding="utf-8") as f:
        goldstandard = json.load(f)

    p_scores, r_scores, ndcg_scores = [], [], []

    for item in goldstandard:
        question = item["question"]
        relevant = item["relevant_sources"]

        docs = retriever.invoke(question)
        retrieved_ids = [d.metadata.get("id", d.page_content[:50]) for d in docs]

        p_scores.append(precision_at_k(retrieved_ids, relevant, k))
        r_scores.append(recall_at_k(retrieved_ids, relevant, k))
        ndcg_scores.append(ndcg_at_k(retrieved_ids, relevant, k))

    return {
        f"P@{k}": round(np.mean(p_scores), 4),
        f"R@{k}": round(np.mean(r_scores), 4),
        f"NDCG@{k}": round(np.mean(ndcg_scores), 4),
    }
```

## Validated Baseline (post NDCG bug fix)

```
k=6:  P@6=0.7467 · R@6=0.5419 · NDCG@6=0.9069
k=10: Recall@10=0.6108  ← best overall configuration
      embedding=bge-m3 · chunk=800 · overlap=100
```

> **Note:** If baseline outperforms all optimization steps, treat it as valid empirical
> confirmation of good initial parameter choices — not a failure.

## WandB Experiment Tracking

```python
import wandb

def run_experiment(config: dict, retriever, goldstandard_path: str):
    wandb.init(project="rag-evaluation", config=config)

    metrics = evaluate_retrieval(retriever, goldstandard_path, k=config["k"])
    wandb.log(metrics)
    wandb.finish()
    return metrics
```

## RAGAS Setup (Generation Quality)

**Important:** Local Ollama LLMs are **incompatible** with RAGAS as judge.
RAGAS `AsyncClient.chat()` passes `temperature` which Ollama rejects.
→ Always use OpenAI `gpt-4o-mini` as RAGAS judge LLM.

**Active metrics only:** `faithfulness` + `answer_relevancy`
(`context_precision` / `context_recall` removed — API scope issues)

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI
import os

# Requires OPENAI_API_KEY in environment
os.environ["OPENAI_API_KEY"] = "your-key"  # or load from .env

judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))

# Build dataset for RAGAS
from datasets import Dataset

def build_ragas_dataset(rag_chain, questions: List[str]) -> Dataset:
    rows = []
    for q in questions:
        result = rag_chain.invoke(q)
        rows.append({
            "question": q,
            "answer": result["answer"],
            "contexts": [result["context"]],
        })
    return Dataset.from_list(rows)

dataset = build_ragas_dataset(rag_chain, [item["question"] for item in goldstandard])

result = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy],
    llm=judge_llm,
)
print(result)
```

## Mandatory Re-run Sequence

After ANY change to `products.json` or the goldstandard:

```
01_Data_Loading.ipynb
  → 02_RAG_Baseline.ipynb
    → update BASELINE constant in 03_Optimization.ipynb
      → 03_Optimization.ipynb
        → 04_RAGAS.ipynb  (optional, costs OpenAI API credits)
```

## LLM-as-Judge (Agent / Agentic RAG Evaluation)

For agentic RAG where there's no fixed retrieval set, use **LLM-as-Judge** with Phoenix Evals.

**Critical rule:** Judge model must be DIFFERENT from the evaluated agent's LLM (no self-assessment bias).
- Agent uses `qwen2.5:7b` → Judge uses `gpt-4o-mini` (OpenAI)

**Three judge metrics (binary: correct/incorrect):**

| Metric | Question the judge answers |
|--------|---------------------------|
| `relevance` | Is the answer relevant to the question? |
| `grounded` | Is the answer grounded in the provided context? |
| `qa_correctness` | Is the answer correct compared to the reference? |

```python
from phoenix.evals import LLM, ClassificationEvaluator, evaluate_dataframe
import pandas as pd
import os

judge_llm = LLM(
    provider="openai",
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"],
)

RELEVANCE_PROMPT = """You are evaluating whether an AI response is relevant to the question.
Question: {question}
Answer: {answer}
Is the answer relevant to the question? Respond with 'relevant' or 'irrelevant'."""

QA_CORRECTNESS_PROMPT = """You are evaluating whether an AI response is correct.
Question: {question}
Reference answer: {reference}
Actual answer: {answer}
Is the actual answer correct? Respond with 'correct' or 'incorrect'."""

GROUNDED_PROMPT = """You are evaluating whether an AI response is grounded in the context.
Context: {context}
Answer: {answer}
Is the answer grounded in (supported by) the context? Respond with 'grounded' or 'ungrounded'."""

def run_llm_judge(results_df: pd.DataFrame, judge_llm) -> pd.DataFrame:
    """
    results_df columns: question, answer, context, reference (optional)
    Returns df with added: relevance, grounded, qa_correctness columns
    """
    relevance_eval = ClassificationEvaluator(
        llm=judge_llm,
        template=RELEVANCE_PROMPT,
        rails=["relevant", "irrelevant"],
        provide_explanation=False,
    )
    grounded_eval = ClassificationEvaluator(
        llm=judge_llm,
        template=GROUNDED_PROMPT,
        rails=["grounded", "ungrounded"],
        provide_explanation=False,
    )
    qa_eval = ClassificationEvaluator(
        llm=judge_llm,
        template=QA_CORRECTNESS_PROMPT,
        rails=["correct", "incorrect"],
        provide_explanation=False,
    )

    results_df["relevance"] = evaluate_dataframe(results_df, relevance_eval)["label"]
    results_df["grounded"] = evaluate_dataframe(results_df, grounded_eval)["label"]
    results_df["qa_correctness"] = evaluate_dataframe(results_df, qa_eval)["label"]
    return results_df
```

## Silver Standard vs. Gold Standard

| | Gold Standard | Silver Standard |
|---|---|---|
| **Created by** | Human expert annotation | LLM-generated, human-spot-checked |
| **Effort** | High | Low |
| **Use case** | Final evaluation | Iterative development |
| **Risk** | — | LLM can confirm wrong answers |

**Silver Standard pattern (SA3):** 30 questions, 3 categories (`simple_fact`, `complex_reasoning`, `cross_document`), run through the graph, store results in JSON, judge evaluates.

```python
# silver_standard.json structure
[
    {
        "question_id": "SF-01",
        "category": "simple_fact",          # simple_fact | complex_reasoning | cross_document
        "source_document": "Lyft_2021_10K",
        "question": "What was Lyft's total revenue in 2021?",
        "reference": "Lyft's total revenue in 2021 was $3.208 billion."
    }
]
```

## Judge Limitations (document in thesis)

- **Context-only:** Judge sees only the passed context string, not source documents
- **Silver ≠ Ground Truth:** Judge can confirm wrong reference answers
- **Binary granularity:** Partial answers count as incorrect
- **Prompt sensitivity:** Small prompt changes shift metrics
- **Recommended:** Manual spot-check of 5+ questions against source documents

## RAGAS Setup (Simple RAG — not Agentic)

**Important:** Local Ollama LLMs are **incompatible** with RAGAS as judge.
RAGAS `AsyncClient.chat()` passes `temperature` which Ollama rejects.
→ Always use OpenAI `gpt-4o-mini` as RAGAS judge LLM.

**Active metrics only:** `faithfulness` + `answer_relevancy`
(`context_precision` / `context_recall` removed — API scope issues)

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI

judge_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))

from datasets import Dataset

def build_ragas_dataset(rag_chain, questions: list) -> Dataset:
    rows = []
    for q in questions:
        result = rag_chain.invoke(q)
        rows.append({
            "question": q,
            "answer": result["answer"],
            "contexts": [result["context"]],
        })
    return Dataset.from_list(rows)

result = evaluate(
    dataset=build_ragas_dataset(rag_chain, questions),
    metrics=[faithfulness, answer_relevancy],
    llm=judge_llm,
)
```

## Mandatory Re-run Sequence (simple RAG)

After ANY change to `products.json` or the goldstandard:

```
01_Data_Loading.ipynb
  → 02_RAG_Baseline.ipynb
    → update BASELINE constant in 03_Optimization.ipynb
      → 03_Optimization.ipynb
        → 04_RAGAS.ipynb  (optional, costs OpenAI API credits)
```

## Documentation Note

Add at end of metric sections:
> *pp = Prozentpunkte*
