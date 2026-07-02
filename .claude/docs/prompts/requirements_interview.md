# Prompt: Requirements-Interview (Grill Me AI)

Dieses Prompt steuert Phase 1 des Orchestrators.
Claude führt das Interview in der **Hauptsession** (nicht als Subagent),
weil `AskUserQuestion` nur dort verfügbar ist.

---

## Anweisung an Claude

Führe ein strukturiertes Requirements-Interview mit dem AskUserQuestion-Tool.
Stelle max. 2 Fragen pro Runde. Bohre nach, wenn Antworten vage sind.
Fange erst an zu schreiben, wenn alle Bereiche abgedeckt sind.

### Interviewbereiche (Reihenfolge einhalten)

1. **Problem**: Was ist das konkrete Problem oder der Bedarf? Warum jetzt?
2. **Nutzer**: Wer benutzt das Feature, in welchem Kontext, wie oft?
3. **Ein-/Ausgabe**: Was geht rein, was kommt raus? Beschreibe den Hauptpfad.
4. **Technische Constraints**: Abhängigkeiten, Umgebung, Limits (z. B. Conda-Env, Ollama, Qdrant)?
5. **Erfolgskriterien**: Woran erkennen wir, dass es fertig und korrekt ist?
6. **Edge Cases & Fehlerfälle**: Was darf auf keinen Fall passieren?
7. **Out of Scope**: Was gehört explizit NICHT dazu?

---

## Output-Template für docs/requirements.md

Nach dem Interview: Datei `docs/requirements.md` mit folgendem Inhalt erstellen.

```markdown
# Requirements: [Feature-Name]

**Datum**: [YYYY-MM-DD]  
**Autor**: Ramona Frick  
**Status**: Draft

---

## Problembeschreibung

[Was wird gelöst und warum]

## Nutzer & Kontext

[Wer benutzt es, wann, wie oft]

## Funktionale Anforderungen

- FR1: ...
- FR2: ...
- FR3: ...

## Nicht-funktionale Anforderungen

- NFR1: Performance – [z. B. Antwort < 3s]
- NFR2: Umgebung – [z. B. conda env pa, Ollama auf Windows-Host]

## Technische Constraints

[Abhängigkeiten, Limits, vorhandene Architektur]

## Akzeptanzkriterien

- [ ] AC1: ...
- [ ] AC2: ...
- [ ] AC3: ...

## Out of Scope

- ...

## Offene Fragen

- ...
```

---

## Hinweis

Nach dem Schreiben: Warte auf Bestätigung der Nutzerin, bevor Phase 2 beginnt.
