# RunningBot – Agent05: Supervisor Multi-Agent (FAQ + Recommendation)
#
# Architektur: 3 spezialisierte Agents in einem LangGraph-Supervisor
#
#   Supervisor   → klassifiziert Intention, routet zum Spezialisten
#   FAQ Agent    → beantwortet Wissensfragen via RAG (Qdrant)
#   Rec Agent    → empfiehlt Schuhe: MCP-Suche → Draft → HITL → Preise → Bilder
#
# Unterschied zu Agent04 (ReAct):
#   Agent04 = ein ReAct-Loop entscheidet selbst welche Tools er ruft
#   Agent05 = drei Agents mit klarer Aufgabentrennung, Supervisor routet
#
# Unterschied zu Agent03 (Single Graph):
#   Agent03 = ein 9-Node-Graph macht alles
#   Agent05 = Supervisor + 2 Sub-Graphs, jeder mit eigenem Fokus
#
# HITL-Pattern: interrupt() im Rec-Agent, Command(resume=...) nach Bestätigung
# SubGraph-Pattern: Rec- und FAQ-SubGraph als Nodes im Supervisor-Graph
#
# Conda-Env: pa-chainlit (Chainlit) | pa (Notebooks)

import re
from typing import Annotated, Literal, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from prompts import (
    faq_prompt,
    extract_excluded_brands,
    extract_gender_constraint,
)
from retriever import _keyword_classify  # type: ignore[attr-defined]
from web_tools import (
    search_running_shoes as _mcp_search,
    brand_exists_in_db as _brand_exists,
    available_brands as _available_brands,
)
import enrichment

# ── Kauftipp ──────────────────────────────────────────────────────────────────
_KAUFTIPP = (
    "\n\n💡 Kauftipp: Laufschuhe eine halbe bis ganze Nummer grösser als "
    "Alltagsschuhe wählen – Füsse schwellen beim Laufen an."
)


# ══════════════════════════════════════════════════════════════════════════════
# Geteilter State (alle drei Agents lesen/schreiben diesen State)
# ══════════════════════════════════════════════════════════════════════════════
class AgentState05(TypedDict):
    messages:           Annotated[Sequence[BaseMessage], add_messages]
    active_agent:       str    # "faq" | "recommendation" | ""
    # Retrieval
    final_context:      str
    # Recommendation-Felder
    question_source:    str
    draft_answer:       str
    recommended_models: list
    price_context:      str
    image_urls:         dict   # {model_name: image_url}
    verified_links:     int
    removed_links:      int
    is_recommendation:  bool
    top_k:              int    # Anzahl Produkt-Kandidaten für _mcp_search (vom Slider)
    # HITL
    hitl_decision:      str    # "approve" | "revise" | "abort"
    hitl_feedback:      str
    revision_count:     int
    # Dialog
    question_round:     int
    collected_score:    int
    profile_collected:  bool
    final_answer:       str
    is_done:            bool


# ══════════════════════════════════════════════════════════════════════════════
# Hilfsfunktionen – Profil-Extraktion aus Gesprächshistorie
# ══════════════════════════════════════════════════════════════════════════════
def _extract_terrain(text: str) -> str | None:
    """Extracts terrain type from user text."""
    t = text.lower()
    if any(w in t for w in ["strasse", "asphalt", "stadtlauf"]):
        return "Strasse"
    if any(w in t for w in ["trail", "wald", "berg", "gelände", "offroad"]):
        return "Trail"
    if any(w in t for w in ["laufbahn", "bahn", "stadion", "tartanbahn"]):
        return "Laufbahn"
    return None


def _extract_budget(text: str) -> str | None:
    """Extracts budget range from user text."""
    t = text.lower()
    if "unter" in t and ("120" in t or "100" in t):
        return "unter CHF 120"
    if "120" in t and ("160" in t or "bis" in t):
        return "CHF 120-160"
    if "160" in t and ("200" in t or "bis" in t):
        return "CHF 160-200"
    if any(w in t for w in ["über 200", "> 200", "über chf 200", "teuer"]):
        return "über CHF 200"
    # Profil-Button-Flow Format
    for band in ["unter chf 120", "chf 120", "chf 160", "über chf 200"]:
        if band in t:
            return band.upper()
    return None


def _extract_pronation(text: str) -> str | None:
    """Extracts pronation type from user text."""
    t = text.lower()
    if any(w in t for w in ["überpronation", "über pronation", "nach innen", "supiniert"]):
        return "Überpronation"
    if "neutral" in t:
        return "neutral"
    return None


def _extract_preferred_brand(text: str) -> str | None:
    """Extracts preferred brand from profile text ('Marke: X | ...') or natural language."""
    import re as _re
    m = _re.search(r'\bMarke:\s*(.+?)(?:\s*\||\s*$)', text, _re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def _extract_excluded_brands_list(text: str) -> list[str]:
    """Extracts list of excluded brand names from user text."""
    known_brands = ["ASICS", "Nike", "Adidas", "Brooks", "ON", "Saucony",
                    "Hoka", "Mizuno", "New Balance", "Salomon", "Puma"]
    negations = ["kein", "keine", "nicht", "ohne", "no", "kein "]
    excluded = []
    tl = text.lower()
    for brand in known_brands:
        idx = tl.find(brand.lower())
        if idx == -1:
            continue
        window = tl[max(0, idx - 25):idx]
        if any(neg in window for neg in negations):
            excluded.append(brand)
    return excluded


# ── Gemeinsame MCP-Produktsuche (von create_rec_subgraph + _create_draft_subgraph genutzt) ──
_MAX_PRODUCT_CANDIDATES = 8


def _fetch_products(
    user_text: str,
    top_k: int = 6,
    gender: str | None = None,
    terrain: str | None = None,
    budget: str | None = None,
    pronation: str | None = None,
    excluded_brands: list[str] | None = None,
    preferred_brand: str | None = None,
) -> list[dict]:
    """
    Sucht Schuhprodukte via MCP (search_running_shoes) mit optionalem Budget-Fallback.

    top_k steuert max_results → wird vom top_k-Slider der Gradio-UI gesetzt.
    Gecappt auf _MAX_PRODUCT_CANDIDATES (Schutz vor LLM-Timeout bei hohem k).

    Budget-Fallback: Nur wenn top_k >= 2 UND weniger als top_k Treffer. Stoppt bei top_k.
    """
    effective_k = min(top_k, _MAX_PRODUCT_CANDIDATES)
    try:
        products = _mcp_search(
            query=user_text,
            gender=gender,
            terrain=terrain,
            budget=budget,
            pronation=pronation,
            excluded_brands=excluded_brands,
            preferred_brand=preferred_brand,
            max_results=effective_k,
        )
    except Exception:
        products = []

    # Budget-Fallback: nur wenn top_k >= 2 (k=1 soll genau 1 Kandidat liefern)
    if len(products) < effective_k and budget and effective_k >= 2:
        try:
            extra = _mcp_search(
                query=user_text,
                gender=gender,
                terrain=terrain,
                budget=None,
                pronation=pronation,
                excluded_brands=excluded_brands,
                preferred_brand=preferred_brand,
                max_results=effective_k,
            )
            existing = {p["name"] for p in products}
            for p in extra:
                if p["name"] not in existing:
                    products.append(p)
                    existing.add(p["name"])
                if len(products) >= effective_k:
                    break
        except Exception:
            pass

    return products


# ══════════════════════════════════════════════════════════════════════════════
# Agent 1: FAQ Agent (Wissensfragen via RAG)
# ══════════════════════════════════════════════════════════════════════════════
def create_faq_subgraph(llm: ChatOllama, ensemble_retriever) -> object:
    """
    Creates the FAQ sub-agent graph.
    Handles knowledge questions about running shoes, pronation, terrain etc.
    Nodes: retrieve → faq_answer → END
    """
    str_parser = StrOutputParser()

    def retrieve(state: AgentState05) -> dict:
        """Retrieves relevant product/knowledge chunks from Qdrant."""
        question = state["messages"][-1].content
        docs = ensemble_retriever.invoke(question)
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        return {
            "final_context": f"[Wissensdatenbank & Produkte]\n{context}",
            "active_agent": "faq",
        }

    def faq_answer(state: AgentState05) -> dict:
        """Generates a knowledge answer from RAG context."""
        question = state["messages"][-1].content
        context = state.get("final_context", "")
        response = (faq_prompt | llm | str_parser).invoke(
            {"context": context, "question": question}
        )
        return {"messages": [response], "is_recommendation": False}

    wf = StateGraph(AgentState05)
    wf.add_node("retrieve",   retrieve)
    wf.add_node("faq_answer", faq_answer)
    wf.set_entry_point("retrieve")
    wf.add_edge("retrieve",   "faq_answer")
    wf.add_edge("faq_answer", END)
    # SubGraph ohne eigenen Checkpointer – MemorySaver kommt vom Supervisor
    return wf.compile()


# ══════════════════════════════════════════════════════════════════════════════
# Agent 2: Recommendation Agent (MCP-Suche → Draft → Preise → Bilder)
# ══════════════════════════════════════════════════════════════════════════════

# Prompt für Draft-Empfehlung basierend auf MCP-Suchresultaten
_REC_DRAFT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Du bist RunningBot, ein erfahrener Laufschuh-Berater für den Schweizer Markt.

Erstelle eine Laufschuh-Empfehlung AUSSCHLIESSLICH basierend auf den folgenden Produkten aus der Datenbank.
Erfinde NIEMALS Produktnamen – verwende nur Produkte aus der Liste.

Produktliste:
{products}

Constraints:
{constraints}

## Regeln
- Liste NUR Produkte aus der obigen Produktliste auf (keine erfundenen Namen)
- Empfiehl 2-3 Produkte, so viele wie in der Liste vorhanden sind
- Schreibe KEINE Platzhalter wie "[Kein weiteres Produkt]" oder "[N/A]"
- Wenn nur 1 Produkt passt, liste nur dieses auf
- Preise direkt aus der Produktliste übernehmen (Feld preis_chf)
- Bei Überpronation: NUR Stabilitätsschuhe (pronation enthält "Überpronation")
- Bei unbekannter Pronation: Stabilitätsschuh bevorzugen
- Ausgabe auf Deutsch

## Format (nur für vorhandene Produkte)
**1. [Exakter Produktname aus Liste]** – CHF [Preis]
[2-3 Sätze Begründung]

**2. [Nur wenn ein zweites Produkt in der Liste ist]** – CHF [Preis]
[Begründung]"""),
    ("human", "{question}"),
])


def create_rec_subgraph(llm: ChatOllama) -> object:
    """
    Creates the Recommendation sub-agent graph (Chainlit path).
    Pipeline: generate_draft → price_enrich → verify_links → generate_final → END

    HITL ist hier nicht verdrahtet — Gradio-HITL läuft auf Python-Ebene via
    GradioRunningBot._pending (kein LangGraph interrupt()). Für einen echten
    Chainlit-HITL: hitl_review-Node nach generate_draft einhängen und
    Command(goto="generate_draft"|"price_enrich"|END) verdrahten.

    Profile is expected in state['messages'] (set by Chainlit Button-Flow before graph start).
    Budget-Fallback: if fewer than 2 products found, retries without budget filter.
    """
    str_parser = StrOutputParser()

    def generate_draft(state: AgentState05) -> dict:
        """Produktsuche via _fetch_products + LLM-Draft. Kein Halluzinations-Risiko."""
        user_text = "\n".join(
            m.content for m in state["messages"] if isinstance(m, HumanMessage)
        )
        gender_constraint = extract_gender_constraint(user_text)
        excluded_str      = extract_excluded_brands(user_text)
        gender = (
            "männlich" if "männlich" in gender_constraint
            else ("weiblich" if "weiblich" in gender_constraint else None)
        )
        preferred_brand = _extract_preferred_brand(user_text)

        if preferred_brand and not _brand_exists(preferred_brand):
            brands_str = ", ".join(_available_brands())
            return {
                "messages": [
                    f"Die Marke **{preferred_brand}** ist leider nicht in unserer "
                    f"Produktdatenbank verfügbar.\n\n"
                    f"**Verfügbare Marken:** {brands_str}\n\n"
                    f"Bitte wähle eine dieser Marken oder starte die Suche ohne Markenpräferenz."
                ],
                "is_recommendation": False,
            }

        products = _fetch_products(
            user_text=user_text,
            top_k=state.get("top_k", 6),
            gender=gender,
            terrain=_extract_terrain(user_text),
            budget=_extract_budget(user_text),
            pronation=_extract_pronation(user_text),
            excluded_brands=_extract_excluded_brands_list(user_text),
            preferred_brand=preferred_brand,
        )

        if not products:
            return {
                "messages": ["Leider konnte ich keine passenden Schuhe in der Datenbank finden. "
                             "Bitte beschreibe deine Anforderungen nochmals."],
                "is_recommendation": False,
            }

        products_text = "\n".join(
            f"- {p['name']}: CHF {p['preis_chf']}, Pronation: {p['pronation']}, "
            f"Untergrund: {p['untergrund']}, Geschlecht: {p['geschlecht']}"
            for p in products
        )
        constraints = f"Geschlecht: {gender_constraint}\nMarkenausschluss: {excluded_str}"
        if preferred_brand:
            constraints += (
                f"\nBevorzugte Marke: {preferred_brand} "
                f"(mindestens einen Schuh dieser Marke empfehlen, "
                f"auch wenn der Preis leicht ausserhalb des Budgets liegt)"
            )
        draft = (_REC_DRAFT_PROMPT | llm | str_parser).invoke({
            "products":     products_text,
            "constraints":  constraints,
            "question":     state["messages"][-1].content,
        })
        models = re.findall(r"\*\*\d+\.\s+([^*\n–—-]+?)(?:\s*[–—-]|\*\*)", draft)
        models = [m.strip() for m in models if m.strip()]
        return {
            "draft_answer":       draft,
            "recommended_models": models[:3],
            "is_recommendation":  True,
            "active_agent":       "recommendation",
        }

    def price_enrich(state: AgentState05) -> dict:
        """Tavily-Preissuche mit CRAG Quality Gate → enrichment.enrich_prices_tavily."""
        models = state.get("recommended_models", [])[:3]
        user_text = " ".join(
            m.content for m in state["messages"] if isinstance(m, HumanMessage)
        )
        gender_constraint = extract_gender_constraint(user_text)
        gender = (
            "männlich" if "männlich" in gender_constraint
            else ("weiblich" if "weiblich" in gender_constraint else "")
        )
        price_ctx, image_urls = enrichment.enrich_prices_tavily(models, gender)
        show_models = [m for m in models if f"=== {m} ===" in price_ctx] or models
        return {
            "price_context":      price_ctx,
            "image_urls":         image_urls,
            "recommended_models": show_models,
        }

    def verify_links(state: AgentState05) -> dict:
        """URL-Zählung ohne HEAD-Check → enrichment.verify_shop_urls."""
        return enrichment.verify_shop_urls(state.get("price_context", ""))

    def generate_final(state: AgentState05) -> dict:
        """Programmatische Anreicherung mit URLs + Bildern → enrichment.build_final_answer."""
        final = enrichment.build_final_answer(
            draft=state.get("draft_answer", ""),
            price_ctx=state.get("price_context", ""),
            image_urls=state.get("image_urls", {}),
            models=state.get("recommended_models", []),
        )
        return {"messages": [final], "final_answer": final, "is_done": True}

    # ── SubGraph aufbauen ─────────────────────────────────────────────────────
    wf = StateGraph(AgentState05)
    wf.add_node("generate_draft", generate_draft)
    wf.add_node("price_enrich",   price_enrich)   # Kombiniert: URL + Bild + Scoring
    wf.add_node("verify_links",   verify_links)
    wf.add_node("generate_final", generate_final)

    wf.set_entry_point("generate_draft")
    wf.add_edge("generate_draft", "price_enrich")
    wf.add_edge("price_enrich",   "verify_links")
    wf.add_edge("verify_links",   "generate_final")
    wf.add_edge("generate_final", END)

    return wf.compile()


# ══════════════════════════════════════════════════════════════════════════════
# Agent 3: Supervisor (klassifiziert Intention, routet zum Spezialisten)
# ══════════════════════════════════════════════════════════════════════════════
def create_supervisor(
    llm: ChatOllama,
    faq_subgraph,
    rec_subgraph,
    memory: MemorySaver | None = None,
) -> object:
    """
    Creates and compiles the Supervisor graph.
    Routes incoming messages to the FAQ or Recommendation sub-agent.

    Graph:
      supervisor_node → [faq_agent | rec_agent] → END
    """
    str_parser = StrOutputParser()

    def supervisor_node(state: AgentState05) -> dict:
        """
        Classifies the user's intent and sets active_agent.
        Uses keyword pre-filter (Stage 1) + LLM (Stage 2), same as Agent03.
        """
        question = state["messages"][-1].content

        # Stage 1: Keyword-Pre-Filter (kein LLM-Overhead für eindeutige Fragen)
        kw_result = _keyword_classify(question)
        if kw_result == "faq":
            return {"active_agent": "faq", "question_source": "faq"}
        if kw_result in ("local", "hybrid", "external"):
            return {"active_agent": "recommendation", "question_source": kw_result}

        # Stage 2: LLM-Klassifikation für mehrdeutige Fragen (inkl. off_topic)
        classify_prompt = ChatPromptTemplate.from_messages([
            ("system", """Klassifiziere die folgende Anfrage:
- 'faq': Wissensfrage über Laufsport, Pronation, Schuhtypen, Biomechanik, Marathon
- 'recommendation': Nutzer sucht eine persönliche Laufschuh-Empfehlung
- 'off_topic': Frage hat KEINEN Bezug zu Laufen, Laufschuhen oder Sport

Antworte NUR mit 'faq', 'recommendation' oder 'off_topic'."""),
            ("human", "{question}"),
        ])
        try:
            result = (classify_prompt | llm | str_parser).invoke({"question": question})
            r = result.lower()
            if "off_topic" in r:
                agent = "off_topic"
            elif "faq" in r:
                agent = "faq"
            else:
                agent = "recommendation"
        except Exception:
            agent = "recommendation"

        if agent == "off_topic":
            return {
                "active_agent": "off_topic",
                "question_source": "off_topic",
                "final_answer": (
                    "Ich bin RunningBot — spezialisiert auf Laufsport und Laufschuhe "
                    "für den Schweizer Markt. Diese Frage liegt ausserhalb meines "
                    "Themenbereichs.\n\n"
                    "Gerne helfe ich dir bei Fragen rund ums Laufen oder bei der "
                    "Suche nach dem passenden Laufschuh! 🏃"
                ),
            }
        return {"active_agent": agent, "question_source": agent}

    def off_topic_node(state: AgentState05) -> dict:
        """Passthrough-Node für off_topic — final_answer wurde vom supervisor gesetzt."""
        return {}

    def route_after_supervisor(
        state: AgentState05,
    ) -> Literal["faq_agent", "rec_agent", "off_topic_node"]:
        """Routes to FAQ, Recommendation, or Off-Topic node based on supervisor decision."""
        active = state.get("active_agent", "")
        if active == "off_topic":
            return "off_topic_node"
        return "faq_agent" if active == "faq" else "rec_agent"

    # ── Supervisor-Graph aufbauen ─────────────────────────────────────────────
    wf = StateGraph(AgentState05)
    wf.add_node("supervisor",     supervisor_node)
    wf.add_node("faq_agent",      faq_subgraph)    # FAQ SubGraph als Node
    wf.add_node("rec_agent",      rec_subgraph)    # Rec SubGraph als Node
    wf.add_node("off_topic_node", off_topic_node)  # Sofortige Ablehnung off-topic

    wf.set_entry_point("supervisor")
    wf.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"faq_agent": "faq_agent", "rec_agent": "rec_agent", "off_topic_node": "off_topic_node"},
    )
    wf.add_edge("faq_agent",      END)
    wf.add_edge("rec_agent",      END)
    wf.add_edge("off_topic_node", END)

    return wf.compile(checkpointer=memory or MemorySaver())


# ── Setup-Hilfsfunktionen ────────────────────────────────────────────────────
def setup_llm(base_url: str) -> ChatOllama:
    """Creates the qwen3 LLM instance with thinking disabled."""
    return ChatOllama(
        model="qwen3:latest", # qwen3:latest ist zu langsam für Präsentation
        base_url=base_url,
        temperature=0.3,
        request_timeout=180.0,
        model_kwargs={"think": False},
    )
