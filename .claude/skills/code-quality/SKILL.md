---
name: code-quality
description: Python code quality checks for RunningBot: ruff lint, mypy type-check, pytest. Use before any commit or when asked to verify the build.
---

# Code Quality: RunningBot

## Conda-Umgebungen

| Scope | Env | Aktivierung |
|-------|-----|-------------|
| Notebooks, Tests, Linting | `pa` | `conda run -n pa <cmd>` |
| Chainlit App | `pa-chainlit` | `conda run -n pa-chainlit <cmd>` |

Niemals `conda activate` in Skripten — immer `conda run -n <env>`.

---

## Linting: ruff

```bash
# Prüfen (kein Fix)
conda run -n pa ruff check .

# Automatisch beheben (safe fixes)
conda run -n pa ruff check --fix .

# Einzelne Datei
conda run -n pa ruff check agent.py
```

Konfiguration: Falls keine `pyproject.toml` existiert, gelten ruff-Defaults.
Exit Code 0 = keine Fehler (Ziel für "0 Errors").

---

## Type Checking: mypy

```bash
# Projektdateien prüfen
conda run -n pa mypy agent.py app.py prompts.py --ignore-missing-imports

# Einzelne Datei
conda run -n pa mypy agent.py --ignore-missing-imports
```

`--ignore-missing-imports`: notwendig wegen fehlender Stubs für langchain/qdrant.
Ziel: keine `error:`-Zeilen (Notes und Warnings sind OK).

---

## Tests: pytest

```bash
# Alle Tests
conda run -n pa pytest tests/ -v

# Einzelne Datei
conda run -n pa pytest tests/test_agent.py -v

# Mit Ausgabe bei Fehler
conda run -n pa pytest tests/ -v -s

# Nur fehlgeschlagene Tests erneut
conda run -n pa pytest tests/ --lf -v
```

Test-Dateien: `tests/test_<modul>.py`
Ziel: `0 failed, 0 error`

---

## Vollständige Build-Verification (alle drei)

```bash
conda run -n pa ruff check . && \
conda run -n pa mypy agent.py app.py prompts.py --ignore-missing-imports && \
conda run -n pa pytest tests/ -v
```

Führe diese Sequenz nach jedem Slice aus.

---

## Notebooks validieren (optional)

```bash
# Syntax-Check: Notebook → Script konvertieren (kein Ausführen)
conda run -n pa jupyter nbconvert --to script 01_Data_Loading.ipynb --stdout > /dev/null && echo "OK"

# Notebook ausführen (Warnung: verändert Outputs)
conda run -n pa papermill 01_Data_Loading.ipynb /tmp/out.ipynb
```

---

## Häufige Fehler & Fixes

| Fehler | Fix |
|--------|-----|
| `ruff: F401 unused import` | Import entfernen |
| `mypy: Module has no attribute` | Type ignore hinzufügen oder Stub installieren |
| `pytest: ModuleNotFoundError` | `conda run -n pa pip install -e .` oder PYTHONPATH prüfen |
| `qdrant lock file` | `client.close()` im finally-Block sicherstellen |