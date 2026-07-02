---
name: langchain-rag
description: >
  Use this skill whenever building, debugging, or optimizing a RAG pipeline with LangChain LCEL.
  Triggers for: "build a RAG", "LangChain chain", "LCEL", "retriever", "Qdrant", "embeddings",
  "chunking", "vector store", "retrieval", "RAG pipeline", "similarity search", any task combining
  LangChain + Qdrant + Ollama. Always read this skill before writing any RAG-related code — it
  defines the exact stack, patterns, and known pitfalls for this environment.
---

# LangChain RAG — Standard Stack

## Stack

| Component | Choice | Notes |
|-----------|--------|-------|
| Framework | LangChain LCEL | Declarative chain composition |
| LLM | `qwen3:latest` via Ollama (app); `qwen2.5:7b` in older eval notebooks | Windows host, WSL2 access |
| Embeddings | `bge-m3` via Ollama | Best config: chunk=800, k=10 |
| Vector DB | Qdrant (local path) | `qdrant_storage/` in project root |
| Splitting | `RecursiveCharacterTextSplitter` | chunk=800, overlap=100 |

## Standard Imports

```python
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
```

## Ollama Setup (WSL2 → Windows host)

```python
import subprocess

def get_ollama_base_url() -> str:
    result = subprocess.run(["ip", "route", "show"], capture_output=True, text=True)
    for line in result.stdout.split("\n"):
        if line.startswith("default"):
            return f"http://{line.split()[2]}:11434"
    return "http://localhost:11434"  # fallback

OLLAMA_BASE_URL = get_ollama_base_url()

llm = ChatOllama(
    model="qwen2.5:7b",
    base_url=OLLAMA_BASE_URL,
    temperature=0,
)

embeddings = OllamaEmbeddings(
    model="bge-m3",
    base_url=OLLAMA_BASE_URL,
)
```

## Qdrant Setup

```python
from pathlib import Path
import atexit

QDRANT_PATH = Path("qdrant_storage")
COLLECTION_NAME = "my_collection"
EMBEDDING_DIM = 1024  # bge-m3 dimension

client = QdrantClient(path=str(QDRANT_PATH))
atexit.register(client.close)

# Create collection if not exists
existing = [c.name for c in client.get_collections().collections]
if COLLECTION_NAME not in existing:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings,
)
```

## Indexing Documents

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
)

# From JSON product data
import json
with open("data/products.json", encoding="utf-8") as f:
    products = json.load(f)

docs = []
for p in products:
    text = "\n".join(f"{k}: {v}" for k, v in p.items())
    docs.append(Document(page_content=text, metadata={"id": p.get("id", "")}))

chunks = splitter.split_documents(docs)
vector_store.add_documents(chunks)
```

## Standard RAG Chain (LCEL)

```python
retriever = vector_store.as_retriever(search_kwargs={"k": 10})

SYSTEM_PROMPT = """You are a helpful assistant. Answer ONLY based on the provided context.
If the question cannot be answered from the context, say "I don't know."
Do not invent information."""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", """Context:
{context}

Question: {question}"""),
])

def format_docs(docs: list) -> str:
    return "\n\n---\n\n".join(d.page_content for d in docs)

# Chain with context pass-through (required for RAGAS evaluation)
rag_chain = RunnableParallel(
    context=(retriever | format_docs),
    question=RunnablePassthrough(),
) | {
    "answer": prompt | llm | StrOutputParser(),
    "context": lambda x: x["context"],
    "question": lambda x: x["question"],
}

result = rag_chain.invoke("Your question here")
print(result["answer"])
```

## Best Configuration (Validated)

```
embedding:  bge-m3
chunk_size: 800
chunk_overlap: 100
k:          10
→ Recall@10 = 0.6108  (primary metric for recommendation chatbots)
```

## Prompting Techniques (document in thesis)

Reference: Bsharat et al. (2024)

| Technique | Usage |
|-----------|-------|
| Role Prompting | `"You are a running shoe expert..."` |
| Context Stuffing | RAG chunks injected as context |
| Few-Shot | Example Q&A pairs in system prompt |
| Constraint Prompting | `"Answer ONLY from the context"` |
| Chain-of-Thought | `"Think step by step before recommending"` |

## Known Issues

| Issue | Fix |
|-------|-----|
| `AsyncClient.chat() temperature` error with RAGAS | Use OpenAI `gpt-4o-mini` as RAGAS judge, not local Ollama |
| NDCG > 1.0 | IDCG = `min(int(sum(relevance_flags)), k)` — NOT `min(len(relevant_sources), k)` |
| Small LLM hallucination with large k | Use k≤10 for models < 7B; qwen2.5:7b handles k=10 reliably |
| Qdrant lock on notebook restart | `client.close()` in `finally` block + `atexit.register` |
