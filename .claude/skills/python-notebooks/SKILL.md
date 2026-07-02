---
name: python-notebooks
description: >
  Use this skill whenever writing Python code for AI/ML projects, structuring or debugging Jupyter
  notebooks, working with Conda environments, or developing in WSL2 Ubuntu. Triggers for: "write a
  notebook", "fix this Python code", "structure my notebook", "conda env", "WSL2 issue", "pip install",
  "import error", any AI/ML Python task. Always use this skill before writing any Python code or
  notebook cells — it defines the environment constraints and patterns for this setup.
---

# Python & Jupyter Notebooks — AI Engineering

## Environment

- **OS:** WSL2 Ubuntu 24.04
- **Python manager:** Conda
- **Envs:**
  - `pa` — notebooks, RAG pipelines, evaluation scripts
  - `pa-gradio` — Gradio app incl. vision stack (torch, transformers, sqlite-vec)
  - `pa-chainlit` — archived Chainlit prototypes only
- **Ollama:** Runs on **Windows host**, accessed from WSL2 via dynamic IP:
  ```python
  import subprocess
  result = subprocess.run(
      ["ip", "route", "show"],
      capture_output=True, text=True
  )
  windows_host = [
      line.split()[2]
      for line in result.stdout.split("\n")
      if line.startswith("default")
  ][0]
  OLLAMA_BASE_URL = f"http://{windows_host}:11434"
  ```

## pip installs

Always use `--break-system-packages` when installing outside a venv:
```bash
pip install <package> --break-system-packages
```
Inside Conda envs this flag is not needed but harmless.

## Notebook Structure

Every notebook must follow this standard cell order:

1. **Title cell (Markdown):** H1 title + short description
2. **Imports cell:** All imports together, grouped (stdlib → third-party → local)
3. **Config cell:** Constants, paths, env vars — never hardcode in logic cells
4. **Section cells:** Markdown H2 headers between logical sections
5. **Output/Results cell:** Final metrics, summaries, or visualizations

### Config cell pattern
```python
# ── Configuration ────────────────────────────────────────────
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent if "__file__" in dir() else Path.cwd()
DATA_DIR = PROJECT_ROOT / "data"
QDRANT_PATH = PROJECT_ROOT / "qdrant_storage"

MODEL_NAME = "qwen2.5:7b"
EMBEDDING_MODEL = "bge-m3"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
K = 10
```

## Common Pitfalls

| Issue | Fix |
|-------|-----|
| `QdrantClient` lock file error on re-run | Use `try/finally` + `client.close()` + `atexit.register(client.close)` |
| Ollama connection refused from WSL2 | Dynamic Windows host IP detection (see above) |
| `opentelemetry` conflict between Chainlit and notebooks | Keep separate Conda envs (`pa` vs `pa-chainlit`) |
| Notebook outputs bloating git | Add `*.ipynb` output strip to `.gitattributes` or use `nbstripout` |
| `ModuleNotFoundError` after env switch | Always `conda activate pa` before running notebooks |

## Resource Cleanup Pattern

```python
import atexit
from qdrant_client import QdrantClient

client = None
try:
    client = QdrantClient(path=str(QDRANT_PATH))
    # ... your code ...
finally:
    if client:
        client.close()

# Also register for unexpected exits
if client:
    atexit.register(client.close)
```

## WandB Experiment Tracking

```python
import wandb

wandb.init(
    project="your-project-name",
    config={
        "model": MODEL_NAME,
        "embedding": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "k": K,
    }
)
# Log metrics
wandb.log({"precision_at_k": p_at_k, "recall_at_k": r_at_k})
wandb.finish()
```

## Code Style

- Code, variables, comments, function names: **English only**
- Type hints on all function signatures
- `pathlib.Path` over `os.path`
- f-strings over `.format()`
- No bare `except:` — always catch specific exceptions
