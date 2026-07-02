---
name: orchestrate
description: Full development workflow for RunningBot: Requirements (Grill Me AI) → Plan → Vertical Slices → Code Review → Unit Tests → Documentation. Invoke with /orchestrate [feature description].
disable-model-invocation: true
---

# Orchestrator: RunningBot Development Workflow

Du bist der Orchestrator für den kompletten Entwicklungsprozess.
Führe die Phasen **strikt in Reihenfolge** aus. Warte nach jeder Phase auf Bestätigung.

**Wichtig**: Dieser Workflow arbeitet mit dem Context Window. Führe `/clear` zwischen den
Slices aus, um Performance-Degradation zu vermeiden (Best Practice: frischer Kontext pro Slice).

**Projekt**: RunningBot — Python/LangGraph/Chainlit, WSL2, Ollama auf Windows-Host  
**Envs**: `pa` (Tests/Linting), `pa-chainlit` (Chainlit app.py)  
**Feature/Aufgabe**: $ARGUMENTS

---

## PHASE 1: REQUIREMENTS — Grill Me AI

Lies zuerst `docs/prompts/requirements_interview.md`.

Dann: Interviewe die Nutzerin mit dem **AskUserQuestion-Tool** (2 Fragen pro Runde).
Decke alle 7 Bereiche ab: Problem → Nutzer → Ein/Ausgabe → Constraints → Erfolgskriterien → Edge Cases → Out of Scope.

Nach dem Interview: Schreibe `docs/requirements.md` gemäss dem Template in `docs/prompts/requirements_interview.md`.

**→ STOPP**: Zeige die fertige `docs/requirements.md` und frage: "Sind die Requirements korrekt? Soll ich mit der Planung beginnen?"

---

## PHASE 2: PLANUNG — Vertical Slices

Lies `docs/requirements.md` und `docs/prompts/plan_generation.md`.

Erstelle `docs/plan.md` mit 3–5 Vertical Slices. Jeder Slice:
- Schneidet durch alle Schichten (nicht nur Infra oder nur UI)
- Ist end-to-end testbar
- Passt in eine Session (max. ~3 neue Dateien)

**→ STOPP**: Zeige eine Tabelle der Slices (Name, Ziel, Komplexität) und frage: "Sieht der Plan gut aus? Mit welchem Slice soll ich beginnen?"

---

## PHASE 3: IMPLEMENTIERUNGS-LOOP (pro Slice)

Für jeden Slice aus `docs/plan.md` — führe alle Schritte durch, bevor du zum nächsten wechselst.

### 3a. Explore (Plan Mode)
Lies alle Dateien, die dieser Slice berührt. Verstehe Muster bevor du schreibst.
Gehe NICHT sofort in die Implementierung.

### 3b. Implementierung
Schreibe den Slice. Folge den Patterns aus `agent.py` und `prompts.py`.
- Keine unnötigen Kommentare
- Type Hints auf public functions
- Keine ungenutzten Imports

### 3c. Build Verification (Loop bis 0 Errors)
```bash
conda run -n pa ruff check .
conda run -n pa mypy agent.py app.py prompts.py --ignore-missing-imports
conda run -n pa pytest tests/ -v
```
Behebe **alle** Fehler. Wiederhole bis Exit Code 0 für ruff und pytest.
Nach 3 Fehlversuchen: STOPP und frage die Nutzerin.

### 3d. Code Review (Subagent)
Delegiere an den `code-reviewer` Subagent:
> "Use a subagent to review [geänderte Dateien für diesen Slice] for simplification and unused code. Report file:line references with MUST/SHOULD/CONSIDER ratings."

Setze alle `[MUST]`-Findings um. Diskutiere `[REFACTOR]`-Findings.
Rebuild (→ zurück zu 3c) nach Änderungen.

### 3e. Unit Tests (Subagent)
Delegiere an den `test-writer` Subagent:
> "Use a subagent to write pytest tests in tests/test_[slice_name].py for [spezifische Funktionen/Klassen aus diesem Slice]. Mock Ollama, Qdrant, Tavily. Test happy paths and edge cases."

Führe Tests aus, behebe Fehler bis alle grün.

### 3f. Commit
```bash
git add [geänderte Dateien]
git commit -m "feat([slice_name]): [was der Slice liefert]"
```

### 3g. Kontext-Reset
Führe `/clear` aus, bevor du mit dem nächsten Slice beginnst.
Notiere in einer kurzen Nachricht, welcher Slice abgeschlossen ist und welcher als nächstes kommt.

---

## PHASE 4: DOKUMENTATION (Subagent)

Wenn alle Slices implementiert sind:

Delegiere an den `docs-writer` Subagent:
> "Use a subagent to write German technical documentation for the implemented feature. Read docs/plan.md and [alle implementierten Dateien]. Write to docs/[feature_name]_dokumentation.md."

---

## Regeln

- **Niemals** einen Slice beginnen, wenn der vorherige Build Errors hat
- **Niemals** Code Review oder Tests überspringen
- **Immer** `/clear` zwischen Slices
- Wenn die Nutzerin einen Schritt überspringen will: klar kommunizieren was das bedeutet
- Wenn etwas 3× fehlschlägt: STOPP — nicht weiter versuchen ohne Input

---

## Verifikations-Definition ("0 Errors")

| Tool | Erfolgsbedingung |
|------|-----------------|
| `ruff check` | Exit Code 0 |
| `mypy` | Keine Errors (Notes/Warnings OK) |
| `pytest` | 0 failed, 0 error |