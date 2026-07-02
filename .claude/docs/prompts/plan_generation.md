# Prompt: Plan-Generierung (Vertical Slices)

Dieses Prompt steuert Phase 2 des Orchestrators.

---

## Anweisung an Claude

Lies `docs/requirements.md` vollständig. Erstelle einen Implementierungsplan
als **Vertical Slices** — jeder Slice ist end-to-end testbar und unabhängig deploybar.

### Was ein guter Slice ist (Vertical Slice Prinzip)

- Schneidet durch alle Schichten (Daten → Logik → UI/API), kein reiner Infra-Slice
- Liefert nach der Implementierung einen messbaren Nutzen
- Kann unabhängig getestet werden (ohne den nächsten Slice zu brauchen)
- Passt in ein Kontext-Fenster (~500–1000 Zeilen geänderten Code max.)

### Regeln für dieses Projekt

- Python: `conda run -n pa` für Tests/Linting
- Chainlit: `conda run -n pa-chainlit` nur für app.py
- Test-Dateien: `tests/test_<slice_name>.py`
- Keine Einzel-Slice-Implementierung > 3 neue Dateien

---

## Output-Template für docs/plan.md

```markdown
# Implementierungsplan: [Feature-Name]

**Basis**: docs/requirements.md  
**Datum**: [YYYY-MM-DD]  
**Build-Verification**: siehe unten

---

## Architektur-Überblick

[2–3 Sätze: welcher Ansatz, welche Komponenten sind betroffen]

---

## Vertical Slices

### Slice 1: [Name]

**Ziel**: [Was dieser Slice end-to-end liefert]  
**Dateien**:
- Neu: `path/to/new_file.py` — [Zweck]
- Ändern: `path/to/existing.py` — [Was wird geändert]

**Tests**: `tests/test_slice1.py`
- Test 1: [Was wird getestet]
- Test 2: ...

**Akzeptanz**: [Wie verifizieren wir, dass der Slice fertig ist]  
**Komplexität**: Low / Medium / High

---

### Slice 2: [Name]

...

---

## Abhängigkeiten zwischen Slices

[Gibt es eine Reihenfolge? Warum?]

---

## Build-Verification Commands

```bash
# Linting
conda run -n pa ruff check .

# Type-Check
conda run -n pa mypy agent.py app.py prompts.py --ignore-missing-imports

# Tests
conda run -n pa pytest tests/ -v
```

## "0 Errors" Definition

- `ruff check`: Exit Code 0 (keine Fehler, Warnings erlaubt)
- `mypy`: keine Errors (Warnings/Notes OK)
- `pytest`: alle Tests grün (0 failed, 0 error)
```

---

## Hinweis

Nach dem Schreiben: Warte auf Bestätigung der Nutzerin, bevor Phase 3 beginnt.
Zeige eine tabellarische Übersicht der Slices als Preview.
