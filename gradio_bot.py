# RunningBot – Gradio Adapter (v2)
#
# Neue Klasse GradioRunningBot – kein interrupt(), kein MemorySaver-HITL.
# HITL wird auf Anwendungsebene mit Python-Dict verwaltet.
#
# Architektur:
#   draft_supervisor  = supervisor → faq_subgraph | draft_subgraph (generate_draft → END)
#   final_graph       = price_enrich → verify_links → generate_final → END
#
#   chat() / quick_search()  →  draft_supervisor.invoke() in Thread
#                             →  wenn FAQ: "answer"
#                             →  wenn REC: "draft" + State in _pending[thread_id]
#   hitl_approve()           →  final_graph.invoke(pending_state) in Thread → "answer"
#   hitl_revise()            →  draft_subgraph.invoke(state+feedback) in Thread → "draft"
#   hitl_abort()             →  löscht _pending[thread_id] → "aborted"
#
# agent05.py / app05.py bleiben UNBERÜHRT (Chainlit weiterhin nutzbar).
# Conda-Env: pa-gradio

from __future__ import annotations

import atexit
import logging
import pickle
import re
import threading
import time
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from qdrant_client import QdrantClient

from retriever import setup_retriever
import enrichment
from agent_graph import (
    AgentState05,
    _REC_DRAFT_PROMPT,
    _extract_budget,
    _extract_excluded_brands_list,
    _extract_pronation,
    _extract_terrain,
    _fetch_products,
    create_faq_subgraph,
    create_supervisor,
    setup_llm,
)
from prompts import (
    extract_excluded_brands,
    extract_gender_constraint,
)
from web_tools import (
    available_brands as _available_brands,
    brand_exists_in_db as _brand_exists,
)

log = logging.getLogger(__name__)


def _extract_preferred_brand(text: str) -> str | None:
    """Extracts preferred brand from profile text ('Marke: X | ...')."""
    m = re.search(r'\bMarke:\s*(.+?)(?:\s*\||\s*$)', text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Subgraph 1: Nur Draft-Generierung (generate_draft → END)
# ══════════════════════════════════════════════════════════════════════════════
def _create_draft_subgraph(llm: ChatOllama):
    """Subgraph der NUR generate_draft enthält → kein interrupt(), kein price_enrich."""
    str_parser = StrOutputParser()

    def generate_draft(state: AgentState05) -> dict:
        """Produktsuche via _fetch_products + LLM-Draft (preferred_brand-aware)."""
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

        # Marke explizit gewünscht aber nicht in DB → User sofort informieren
        if preferred_brand and not _brand_exists(preferred_brand):
            brands_str = ", ".join(_available_brands())
            return {
                "draft_answer": (
                    f"Die Marke **{preferred_brand}** ist leider nicht in unserer "
                    f"Produktdatenbank verfügbar.\n\n"
                    f"**Verfügbare Marken:** {brands_str}\n\n"
                    f"Bitte wähle eine dieser Marken oder starte die Suche ohne Markenpräferenz."
                ),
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
                "draft_answer":      "Leider konnte ich keine passenden Schuhe finden. "
                                     "Bitte beschreibe deine Anforderungen nochmals.",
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
            "products":    products_text,
            "constraints": constraints,
            "question":    state["messages"][-1].content,
        })
        models = re.findall(r"\*\*\d+\.\s+([^*\n–—-]+?)(?:\s*[–—-]|\*\*)", draft)
        models = [m.strip() for m in models if m.strip()]
        return {
            "draft_answer":       draft,
            "recommended_models": models[:3],
            "is_recommendation":  True,
            "active_agent":       "recommendation",
        }

    wf = StateGraph(AgentState05)
    wf.add_node("generate_draft", generate_draft)
    wf.set_entry_point("generate_draft")
    wf.add_edge("generate_draft", END)
    return wf.compile()


# ══════════════════════════════════════════════════════════════════════════════
# Subgraph 2: Finale Anreicherung (price_enrich → verify_links → generate_final)
# ══════════════════════════════════════════════════════════════════════════════
def _create_final_graph(llm: ChatOllama):
    """Standalone-Graph für Preissuche + Bild + Link-Überprüfung → nutzt enrichment-Modul."""

    def price_enrich(state: AgentState05) -> dict:
        """Tavily-direkte Preissuche mit CRAG Quality Gate → enrichment.enrich_prices_tavily."""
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
        return {"final_answer": final, "is_done": True}

    wf = StateGraph(AgentState05)
    wf.add_node("price_enrich",   price_enrich)
    wf.add_node("verify_links",   verify_links)
    wf.add_node("generate_final", generate_final)
    wf.set_entry_point("price_enrich")
    wf.add_edge("price_enrich",   "verify_links")
    wf.add_edge("verify_links",   "generate_final")
    wf.add_edge("generate_final", END)
    return wf.compile()


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────
def build_profile_string(
    gender: str | None,
    pronation: str | None,
    terrain: str | None,
    budget: str | None,
    brand: str | None = None,
) -> str:
    parts: list[str] = []
    if gender:
        parts.append(f"Geschlecht: {gender}")
    if pronation:
        parts.append(f"Pronation: {pronation}")
    if terrain:
        parts.append(f"Untergrund: {terrain}")
    if budget:
        parts.append(f"Budget: {budget}")
    if brand and brand.strip():
        parts.append(f"Marke: {brand.strip()}")
    return "Profil: " + " | ".join(parts) if parts else "Laufschuh-Empfehlung"


def _run_in_thread(fn, *args, **kwargs):
    """Führt fn(*args, **kwargs) in einem Daemon-Thread aus. Gibt (thread, result, error) zurück."""
    result: list = [None]
    error:  list = [None]

    def _worker():
        try:
            result[0] = fn(*args, **kwargs)
        except Exception as exc:
            error[0] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t, result, error


# ══════════════════════════════════════════════════════════════════════════════
# Hauptklasse
# ══════════════════════════════════════════════════════════════════════════════
class GradioRunningBot:
    """
    Adapter zwischen Gradio-UI und RunningBot-Logik.

    HITL ohne LangGraph interrupt():
    - chat() / quick_search() → draft_supervisor.invoke() → Draft gespeichert in _pending
    - hitl_approve()          → final_graph.invoke(pending_state) → Finale Antwort
    - hitl_revise()           → draft_subgraph.invoke(state+feedback) → Neuer Draft
    - hitl_abort()            → _pending[thread_id] löschen
    """

    def __init__(
        self,
        ollama_base_url: str,
        qdrant_path: str,
        collection_name: str,
        cache_path: str,
        embed_dim: int = 1024,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        top_k: int = 10,
        min_score: int = 9,
    ) -> None:
        self.min_score = min_score

        self.llm = setup_llm(ollama_base_url)
        self.embedding_model = OllamaEmbeddings(model="bge-m3", base_url=ollama_base_url)

        # Stale Lock-File entfernen (entsteht bei Kernel-Interrupt ohne atexit).
        # Warnung: nur sicher wenn kein anderer Prozess dieselbe Qdrant-DB hält.
        _lock = Path(qdrant_path) / ".lock"
        if _lock.exists():
            log.warning("Stale Qdrant lock entfernt: %s", _lock)
            _lock.unlink()

        self.qdrant_client = QdrantClient(path=qdrant_path)
        atexit.register(self.qdrant_client.close)

        with open(cache_path, "rb") as f:
            all_docs = pickle.load(f)

        self.ensemble_retriever = setup_retriever(
            self.qdrant_client, all_docs, self.embedding_model,
            collection_name, embed_dim, chunk_size, chunk_overlap, top_k,
        )

        faq_subgraph   = create_faq_subgraph(self.llm, self.ensemble_retriever)
        draft_subgraph = _create_draft_subgraph(self.llm)

        self.draft_supervisor = create_supervisor(
            self.llm, faq_subgraph, draft_subgraph, MemorySaver()
        )
        self.final_graph    = _create_final_graph(self.llm)
        self._pending: dict[str, AgentState05] = {}
        # Gradio erlaubt simultane Verbindungen — _pending muss thread-safe sein
        self._pending_lock  = threading.RLock()

    # ── Top-k zur Laufzeit ändern ─────────────────────────────────────────────
    def set_top_k(self, k: int) -> None:
        self.ensemble_retriever.retrievers[0].search_kwargs["k"] = k
        if hasattr(self.ensemble_retriever.retrievers[1], "k"):
            self.ensemble_retriever.retrievers[1].k = k

    # ── Hilfsmethode: Heartbeat-Generator während Thread läuft ────────────────
    def _heartbeat(self, thread: threading.Thread, label: str, timeout: float = 480.0) -> Iterator[dict]:
        """Yieldet alle 3 Sekunden ein 'working'-Event bis der Thread fertig ist."""
        deadline   = time.monotonic() + timeout
        last_yield = time.monotonic()
        while thread.is_alive():
            time.sleep(0.1)
            if time.monotonic() > deadline:
                return
            if time.monotonic() - last_yield >= 3.0:
                yield {"type": "working", "label": label}
                last_yield = time.monotonic()

    # ── Initiales State-Dict ──────────────────────────────────────────────────
    @staticmethod
    def _initial_state(message: str, top_k: int = 6) -> AgentState05:
        return AgentState05(
            messages=[HumanMessage(content=message)],
            active_agent="", final_context="",
            question_source="", draft_answer="",
            recommended_models=[], price_context="",
            image_urls={}, verified_links=0, removed_links=0,
            is_recommendation=False, top_k=top_k,
            hitl_decision="", hitl_feedback="", revision_count=0,
            question_round=0, collected_score=0,
            profile_collected=False, final_answer="", is_done=False,
        )

    # ── Antwort aus State extrahieren ─────────────────────────────────────────
    @staticmethod
    def _extract_faq_answer(state: AgentState05) -> str:
        """
        Extrahiert die FAQ-Antwort aus dem State.

        Problem: LangGraph's add_messages() konvertiert Strings aus StrOutputParser
        zu HumanMessage (nicht AIMessage). Deshalb kann nicht nach Typ gefiltert
        werden — stattdessen wird die Originaleingabe des Users ausgeschlossen.
        """
        messages = state.get("messages", [])
        if not messages:
            return "Leider konnte ich keine Antwort generieren."
        # Originaleingabe des Users (erste HumanMessage) merken
        original = getattr(messages[0], "content", "") if messages else ""
        # Letzte Nachricht suchen, die nicht die Originaleingabe ist
        for m in reversed(messages):
            content = m if isinstance(m, str) else getattr(m, "content", "")
            if content and content.strip() != original.strip():
                return content
        return "Leider konnte ich keine Antwort generieren."

    # ══════════════════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════════════════

    def chat(
        self, message: str, thread_id: str, top_k: int = 10, min_score: int = 9
    ) -> Iterator[dict]:
        """
        Haupteinstieg für freie Texteingabe.

        Yields: working | step | draft | answer | error
        """
        self.set_top_k(top_k)
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}

        # ── Phase 1: Supervisor → FAQ oder Draft ─────────────────────────────
        yield {"type": "step", "label": "🧭 Supervisor"}
        t, result, err = _run_in_thread(
            self.draft_supervisor.invoke,
            self._initial_state(message, top_k=top_k),
            config,
        )
        yield from self._heartbeat(t, "⏳ Supervisor + LLM laufen...")

        if err[0]:
            yield {"type": "error", "content": f"⚠️ Agent-Fehler: {err[0]}"}
            return

        state: AgentState05 = result[0]
        if state is None:
            # Thread läuft noch → Timeout (LLM hat zu lange gebraucht)
            if t.is_alive():
                yield {"type": "error", "content":
                    "⏱️ Timeout — der Agent hat zu lange gebraucht.\n\n"
                    "Mögliche Ursachen:\n"
                    "- qwen3 wird erstmalig geladen (~2 Min. beim ersten Start)\n"
                    "- LLM-Antwort braucht länger als 8 Minuten\n\n"
                    "Bitte nochmals senden — beim zweiten Versuch ist das Modell bereits geladen."}
            else:
                yield {"type": "error", "content": "⚠️ Agent hat keine Antwort zurückgegeben."}
            return

        # ── FAQ-Pfad und Off-Topic ────────────────────────────────────────────
        if not state.get("is_recommendation"):
            if state.get("active_agent") == "off_topic":
                yield {"type": "step", "label": "🚫 Off-Topic erkannt"}
                content = state.get("final_answer", "Diese Frage liegt ausserhalb meines Themenbereichs.")
            else:
                yield {"type": "step", "label": "💡 FAQ-Antwort"}
                content = self._extract_faq_answer(state)
            yield {
                "type": "answer",
                "content": content,
                "image_urls": {},
                "steps": [],
            }
            return

        # ── Empfehlungs-Pfad: Draft an UI zurückgeben ─────────────────────────
        draft = state.get("draft_answer", "")
        yield {"type": "step", "label": "✍️ Draft erstellt"}
        with self._pending_lock:
            self._pending[thread_id] = state
        yield {
            "type": "draft",
            "content": draft,
            "revision_count": 0,
            "steps": [],
        }

    def quick_search(
        self,
        gender: str | None, pronation: str | None,
        terrain: str | None, budget: str | None,
        thread_id: str, top_k: int = 10, min_score: int = 9,
        brand: str | None = None,
    ) -> Iterator[dict]:
        """Direkte Empfehlung via Quick-Select-Panel."""
        message = build_profile_string(gender, pronation, terrain, budget, brand)
        yield from self.chat(message, thread_id, top_k, min_score)

    def hitl_approve(self, thread_id: str) -> Iterator[dict]:
        """
        Setzt nach HITL-Bestätigung fort: price_enrich → verify_links → generate_final.
        Yields: working | step | answer | error
        """
        with self._pending_lock:
            state = self._pending.pop(thread_id, None)
        if state is None:
            yield {"type": "error", "content": "⚠️ Kein ausstehender Draft – bitte neu suchen."}
            return

        yield {"type": "step", "label": "💰 Preise + Bilder suchen"}
        t, result, err = _run_in_thread(self.final_graph.invoke, state)
        yield from self._heartbeat(t, "⏳ Tavily sucht Preise + Bilder...")

        if err[0]:
            yield {"type": "error", "content": f"⚠️ Fehler: {err[0]}"}
            return

        final_state: AgentState05 = result[0]
        if final_state is None:
            msg = ("⏱️ Timeout — Preissuche hat zu lange gedauert.\nBitte nochmals bestätigen."
                   if t.is_alive() else "⚠️ Preissuche ohne Ergebnis.")
            yield {"type": "error", "content": msg}
            return
        yield {"type": "step", "label": "🔗 Links geprüft"}
        yield {"type": "step", "label": "✅ Finale Antwort"}
        yield {
            "type": "answer",
            "content":    final_state.get("final_answer", ""),
            "image_urls": final_state.get("image_urls", {}),
            "steps":      [],
        }

    def hitl_revise(
        self, thread_id: str, feedback: str, revision_count: int
    ) -> Iterator[dict]:
        """
        Überarbeitet den Draft mit Feedback. Yields: working | step | draft | error
        """
        with self._pending_lock:
            state = self._pending.get(thread_id)
        if state is None:
            yield {"type": "error", "content": "⚠️ Kein ausstehender Draft."}
            return

        # Feedback als neue HumanMessage anhängen
        feedback_msg = HumanMessage(content=f"[HITL-Feedback]: {feedback}")
        new_state = AgentState05(**{**state, "messages": list(state["messages"]) + [feedback_msg]})

        yield {"type": "step", "label": "✍️ Draft wird überarbeitet"}
        t, result, err = _run_in_thread(_create_draft_subgraph(self.llm).invoke, new_state)
        yield from self._heartbeat(t, "⏳ LLM überarbeitet Draft...")

        if err[0]:
            yield {"type": "error", "content": f"⚠️ Fehler: {err[0]}"}
            return

        new_draft_state: AgentState05 = result[0]
        if new_draft_state is None:
            yield {"type": "error", "content": "⏱️ Timeout — LLM hat zu lange gebraucht. Bitte nochmals versuchen."}
            return
        merged = AgentState05(**{**state, **new_draft_state, "messages": new_state["messages"]})
        with self._pending_lock:
            self._pending[thread_id] = merged

        yield {
            "type":           "draft",
            "content":        merged.get("draft_answer", ""),
            "revision_count": revision_count + 1,
            "steps":          [],
        }

    def hitl_abort(self, thread_id: str) -> Iterator[dict]:
        """Bricht HITL ab."""
        with self._pending_lock:
            self._pending.pop(thread_id, None)
        yield {"type": "aborted", "content": "❌ Suche abgebrochen. Stelle gerne eine neue Anfrage."}

    def new_thread_id(self) -> str:
        return str(uuid4())

    def close(self) -> None:
        try:
            self.qdrant_client.close()
        except Exception:
            pass
