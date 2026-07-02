# RunningBot — KI-gestützte Laufschuh-Beratung (Schweizer Markt)

**Autorin:** Ramona Frick · [MIT-Lizenz](LICENSE)

Conversational Recommender System für Laufschuhe. Der Bot erfragt Laufprofil, Gelände, Budget und biomechanische Merkmale und empfiehlt passende Modelle aus einem kuratierten Katalog (~45 Schuhe, CHF-Preise). Vollständig lokal mit Ollama — keine Cloud-Abhängigkeit (ausser Tavily-Websuche und optionaler Evaluation).

**Stack:** Ollama `qwen3:latest` · `bge-m3` Embeddings · Qdrant · LangChain/LangGraph · Gradio
**Umgebung:** WSL2 Ubuntu 24.04 · Python 3.11 · Conda

---

## Besonderheiten

- **Supervisor Multi-Agent (LangGraph):** FAQ-Subgraph (Wissensfragen via RAG + EnsembleRetriever) und Rec-Subgraph (Produktsuche → Draft → Tavily-Preisanreicherung → Link-Verifikation via HTTP HEAD)
- **Profil-Panel:** Geschlecht, Pronation, Untergrund und Budget als Buttons → Direktempfehlung ohne Fragerunden
- **Shoe Brand Agent:** CLIP-Embedding → sqlite-vec Ähnlichkeitssuche → VLM-Fallback (llava:7b) → Human-in-the-Loop → Active-Learning-Datenbank
- **MCP-Server:** Produktsuche und Preisabfrage als Tools über das Model Context Protocol (`web_tools.py`)

---

## Architektur

Zwei unabhängige Agents in einer Gradio-App:

```
RunningBot (Agent05)               Shoe Brand Agent
agent_graph.py + gradio_bot.py     shoe_brand_agent.py
→ Gradio Tab 1                     → Gradio Tab 2 (Active Learning Brands)
Konversationelles HITL             LangGraph interrupt() HITL
(Fragerunden bis Score-Schwelle)   (Graph pausiert, wartet auf Bestätigung)
```

**RunningBot intern:**
```
Supervisor → FAQ Subgraph    (Wissensfragen: RAG + EnsembleRetriever)
           → Rec Subgraph    (Empfehlung: Produktsuche → Draft → Tavily-Anreicherung → Link)
           → Off-Topic Node  (sofortige Ablehnung, kein LLM-Antwort-Call)
```

**Shoe Brand Agent:**
```
START → node_classify   (CLIP → sqlite-vec Ähnlichkeitssuche, Fallback: llava:7b)
      → node_hitl       (LangGraph interrupt() — wartet auf Nutzerbestätigung)
      → node_store      (CLIP-Embedding + Marke → sqlite-vec)
      → END
```
Jeder bestätigte Eintrag verbessert zukünftige Klassifikationen (Active Learning).

**Hauptmodule:**

| Modul | Aufgabe |
|-------|---------|
| `app_gradio.py` | Gradio UI (3 Tabs), Tab-Routing, Einstiegspunkt |
| `gradio_bot.py` | RunningBot Agent05 — Konversationslogik, Profil-Panel |
| `agent_graph.py` | LangGraph-Graphen: Supervisor + FAQ- und Rec-Subgraph |
| `retriever.py` | EnsembleRetriever (Dense bge-m3 + Sparse BM25, 50/50) |
| `enrichment.py` | Tavily-Preisanreicherung, Link-Verifikation, Bildsuche |
| `web_tools.py` | FastMCP-Server: Produktsuche + aktuelle Preise (MCP-Protokoll) |
| `prompts.py` | Alle Prompt-Templates, Score-Logik, Dialogregeln |
| `shoe_brand_agent.py` | HITL Active-Learning-Graph (`interrupt` / `Command`) |
| `shoe_brand_classifier.py` | CLIP-Klassifikation + Fallback-Kaskade |
| `shoe_brand_store.py` | sqlite-vec Vektordatenbank für CLIP-Embeddings |
| `shoe_brand_vlm.py` | VLM-Marken-Extraktion via llava:7b |

---

## Setup & Starten

**Voraussetzungen:** Python 3.11, [Ollama](https://ollama.com) (lokal oder auf dem Windows-Host bei WSL2) mit den Modellen `qwen3:latest`, `bge-m3`, `llava:7b`.

```bash
# 1. Umgebung
conda create -n runningbot python=3.11 -y
conda activate runningbot
pip install -r requirements.txt
# Für Notebooks/Evaluation zusätzlich:
pip install -r requirements-notebooks.txt

# 2. Ollama-Modelle
ollama pull qwen3:latest && ollama pull bge-m3 && ollama pull llava:7b

# 3. Secrets
cp .env.example .env   # TAVILY_API_KEY eintragen (Preissuche)

# 4. Wissensbasis aufbauen (einmalig)
# Notebooks/01_Data_Loading.ipynb ausführen → lädt Wikipedia/lauftipps.ch
# und erzeugt data/docs_cache.pkl (wird aus Lizenzgründen nicht mitgeliefert)

# 5. App starten
python app_gradio.py   # → http://localhost:8092
```

Die Qdrant-Vektordatenbank (`data/qdrant_agent/`) wird beim ersten App-Start automatisch aus dem Dokumenten-Cache erzeugt.

**Testbild für den Shoe Brand Agent:** ein beliebiges Schuh-Foto (.jpg/.png) in `data/input/` ablegen.

---

## Entwicklungshistorie (Notebooks)

Das Projekt startete mit Chainlit-Prototypen (Vorstudien) und wurde schrittweise zum Gradio-Endprodukt entwickelt:

| Notebook | Inhalt | Phase |
|----------|--------|-------|
| `Simple_ChatBot_RAG` | RAG-Prototyp mit Chainlit, ohne Agenten | Vorstudie |
| `Simple_ChatBot_RAG_Agent` | Agent-Prototyp, erster LangGraph-Entwurf | Vorstudie |
| `Simple_ChatBot_with_MCP` | MCP-Tool-Prototyp | Vorstudie |
| `01_Data_Loading` | Wikipedia DE/EN, lauftipps.ch, Produktliste → `docs_cache.pkl` | RAG |
| `02_RAG_Baseline` | RAG-Pipeline, Goldstandard-Evaluation (28 Fragen), WandB | RAG |
| `03_Optimization` | OFAT: Embedding / Chunk-Grösse / Top-k → bge-m3, chunk=800, k=10 | RAG |
| `04_RAGAS` | RAGAS Faithfulness + Answer Relevancy (gpt-4o-mini als Judge) | RAG |
| `05–06` | Agent01: LangGraph-Basis-Agent + Silver-Standard-Evaluation | Agent |
| `07–08` | Agent02: Hybrid-Suche (BM25+Dense), 2-stufiges Routing + Evaluation | Agent |
| `09–10` | Agent03: MemorySaver, Zwei-Stufen-Preissuche, FAQ-Route + Evaluation | Agent |
| `11 / 11b` | Agent04: ReAct + MCP-Tools + LangGraph HITL + Evaluation | Multi-Agent |
| `12` | Agent05: Supervisor Multi-Agent + Gradio-App | Multi-Agent |
| `13–14` | Shoe Brand Agent: CLIP + sqlite-vec + llava:7b + HITL, Integrationstests | Multi-Agent |
| `15` | Agent05-Evaluation: Routing, QA, URL-Präsenz, Vergleich Agent01–05 | Multi-Agent |
| `16` | End-to-End-Abnahmetest der Gradio-App | Multi-Agent |
| `Agent_Overview` | Graphen-Visualisierung aller Agents | — |

---

## Evaluation

### RAG Retrieval (Goldstandard: 28 Fragen, 6 Kategorien, OFAT-Optimierung)

Primärmetrik: **Recall@k** — bei einem Empfehlungssystem sollen alle relevanten Optionen gefunden werden.

| Rang | Konfiguration | Embedding | Chunk | k | P@k | R@k | NDCG@k |
|------|---------------|-----------|-------|---|-----|-----|--------|
| — | Baseline | bge-m3 | 800 | 6 | 0.7500 | 0.5598 | 0.8623 |
| **1** | **gewählt** | **bge-m3** | **800** | **10** | **0.7321** | **0.6219** | **0.8736** |
| 2 | Exp. B1 | bge-m3 | 400 | 6 | 0.7560 | 0.5601 | 0.8677 |
| 3 | Exp. B2 | bge-m3 | 1200 | 6 | 0.7321 | 0.5190 | 0.8633 |
| 4 | Exp. C1 | bge-m3 | 800 | 3 | 0.7738 | 0.4566 | 0.8502 |
| 5 | Exp. A2 | mxbai-embed-large | 800 | 6 | 0.6548 | 0.4279 | 0.7728 |
| 6 | Exp. A3 | nomic-embed-text | 800 | 6 | 0.3393 | 0.3163 | 0.5131 |

> NDCG@k ist nicht direkt über verschiedene k-Werte vergleichbar (IDCG hängt von k ab).

### RAG Generierung (RAGAS, gpt-4o-mini als Judge, n=10)

| Metrik | Wert |
|--------|------|
| Faithfulness | 0.8450 |
| Answer Relevancy | 0.8554 |

### Agent-Evaluation (Silver Standard: 25 Single-Turn + 5 Multi-Turn, LLM-as-Judge)

| Agent | Notebook | Agent-LLM | Judge-LLM | n | Routing | Relevanz | QA | URL |
|-------|----------|-----------|-----------|---|---------|----------|----|-----|
| Agent01 | 06 | qwen2.5:7b | gpt-4o-mini | 25 | 76% | 92% | 64% | — |
| Agent02 | 08 | qwen2.5:7b | gpt-4o-mini | 25 | 92% | 88% | 64% | — |
| Agent03 | 10 | qwen2.5:7b | gpt-4o-mini | 25+5 | 88% | 96% | 60% | 100%* |
| Agent04 | 11b | gpt-4o-mini | gpt-4o | 14 | — | 71% | 71% | — |
| Agent05 | 15 | gpt-4o-mini | gpt-4o | 15 | 87%** | 53% | 60% | 0%*** |

\* URL-Rate bei 3 product_recommendation-Fragen (Zwei-Stufen-Preissuche wirkt)
\*\* Tatsächliches Routing — Metrik-Bug (String-Check `'rec' in 'local'` = False) zählt 53%
\*\*\* Eval-Kontext-Problem: kein Gradio-Profil-Panel → kein Produktmatch → kein URL; in der App funktioniert es korrekt

> **Methodische Limitation:** Ab Agent04 Wechsel von qwen2.5:7b (lokal) zu gpt-4o-mini als Agent-LLM — Metriken Agent01–03 vs. Agent04–05 sind ein Architekturvergleich, kein Modellvergleich.

### Shoe Brand Agent

Qualitative Evaluation (Notebook 13) + End-to-End-Integrationstests (Notebook 14, Tests 1–5). Bewusst keine quantitative Metrik-Evaluation — die Erweiterung liegt ausserhalb des Empfehlungs-Hauptpfads.

---

## Bekannte Limitierungen

**Produktkatalog:** Statische `products.json`. Preise und Verfügbarkeit können abweichen; Shop-Links stammen aus der Tavily-Echtzeit-Suche.

**Recall:** Recall@10 = 0.62 bedeutet, dass ~38% der relevanten Produkte nicht gefunden werden — bei kleinem Katalog eine Folge von Chunking-Grenzen und Embedding-Qualität bei kurzen Produkttexten.

**LLM-Grenzen:** `qwen3:latest` kann bei mehrdeutigen Profilen halluzinieren oder Regeln aus dem System-Prompt ignorieren. Off-Topic-Klassifikation dauert ~15–20 s (LLM-Klassifikator Stage 2).

**Shoe Brand Agent:** CLIP (`clip-vit-base-patch32`) ist nicht für Laufschuh-Marken optimiert — Embeddings ähnlicher Modelle verschiedener Hersteller können näher liegen als Embeddings derselben Marke. Der VLM-Fallback (llava:7b) erkennt Marken bei schlechter Bildqualität unzuverlässig.

---

## Datenherkunft & Rechtliches

- **`data/products.json`** enthält von der Autorin zusammengestellte Produktfakten (Preise, Gewichte, Sprengung etc.) mit selbst formulierten Beschreibungen. Quellen: öffentlich zugängliche Hersteller-Websites (asics.com, brooksrunning.com, hoka.com, on-running.com, newbalance.ch u.a.). Alle Markennamen gehören ihren jeweiligen Inhabern; keine Gewähr für Aktualität von Preisen und Spezifikationen.
- **Wissensbasis (Wikipedia DE/EN, lauftipps.ch):** wird **nicht** im Repository verteilt, sondern zur Laufzeit über `Notebooks/01_Data_Loading.ipynb` von den Originalquellen geladen (Wikipedia: CC BY-SA).
- **Evaluations-Datensätze** (`data/goldstandard/`, `data/silberstandard/`) sind eigene Werke der Autorin.

## Quellen

| Quelle | Verwendung |
|--------|------------|
| Bsharat, S. M. et al. (2024). *Principled Instructions Are All You Need…* arXiv:2312.16171 | Prompt Engineering: Role/Constraint Prompting, Few-Shot |
| Huyen, C. (2025). *AI Engineering*. O'Reilly | RAG-Architektur, Evaluation, Retrieval-Metriken |
| Es, S. et al. (2023). *RAGAS: Automated Evaluation of RAG*. arXiv:2309.15217 | RAGAS-Evaluation (`04_RAGAS.ipynb`) |
| Radford, A. et al. (2021). *Learning Transferable Visual Models…* arXiv:2103.00020 | CLIP-Embeddings (Shoe Brand Agent) |
| Liu, H. et al. (2023). *Visual Instruction Tuning*. arXiv:2304.08485 | LLaVA (`llava:7b`) als VLM-Fallback |
| asg017 (2024). *sqlite-vec*. github.com/asg017/sqlite-vec | Vektordatenbank für CLIP-Embeddings |
| Qwen Team. [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) / [Qwen3](https://huggingface.co/Qwen/Qwen3-8B) | LLM in Evaluation (qwen2.5:7b) bzw. App (qwen3:latest) |

---

## Hinweis zur KI-Unterstützung

Teile dieser Implementierung wurden mit Unterstützung von Claude (Anthropic) entwickelt. Sämtlicher Code wurde kritisch geprüft, verstanden und an die Aufgabenstellung angepasst.

## Lizenz

[MIT](LICENSE) © 2026 Ramona Frick
