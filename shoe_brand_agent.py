"""
LangGraph Shoe Brand Agent — HITL Active Learning Pipeline

Graph: node_classify → node_hitl → node_store → END

Active Learning Zyklus:
  - Bild hochladen → CLIP + llava:7b → Marken-Vorschlag
  - Immer HITL: Nutzer bestätigt oder korrigiert Marke
  - CLIP-Embedding + Marke → sqlite-vec (shoe_brands.db)
  - Nächstes ähnliches Bild → besserer DB-Match

Wird vom Active Learning Tab in app_gradio.py verwendet.
"""

from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt


# ── State ─────────────────────────────────────────────────────────────────────

class BrandState(TypedDict):
    # Input
    image_path: str

    # Klassifikationsergebnis
    brand:       str    # erkannte Marke (kann leer sein)
    confidence:  float  # Similarity-Score oder 0.70 (vlm) oder 0.0
    source:      str    # "db" | "vlm" | "none"
    similar:     list   # Top-3 aus sqlite-vec
    vlm_desc:    str    # llava-Beschreibung

    # HITL
    confirmed_brand: str    # Marke nach Nutzerbestätigung
    skipped:         bool   # True wenn Nutzer "Überspringen" wählt

    # Ergebnis
    stored:  bool   # True wenn in sqlite-vec gespeichert


# ── Nodes ─────────────────────────────────────────────────────────────────────

def node_classify(state: BrandState) -> dict:
    """
    Lädt das Bild und führt CLIP + sqlite-vec + llava:7b Klassifikation durch.
    Gibt Marken-Vorschlag + Hinweise zurück.
    """
    from PIL import Image as PILImage
    from shoe_brand_classifier import classify_brand

    image = PILImage.open(state["image_path"]).convert("RGB")
    result = classify_brand(image)

    return {
        "brand":      result["brand"],
        "confidence": result["confidence"],
        "source":     result["source"],
        "similar":    result["similar"],
        "vlm_desc":   result["vlm_desc"],
    }


def node_hitl(state: BrandState) -> Command:
    """
    Friert den Graph ein via interrupt().
    Gradio zeigt HITL-Panel mit:
      - Marken-Textbox (vorausgefüllt mit Vorschlag)
      - Hinweise (llava-Beschreibung + ähnliche aus DB)
      - "Speichern" / "Überspringen" Buttons

    Resumes via Command(resume={action: "save"|"skip", brand_name: str}).
    """
    user_input = interrupt({
        "image_path":  state["image_path"],
        "brand":       state.get("brand", ""),
        "confidence":  state.get("confidence", 0.0),
        "source":      state.get("source", "none"),
        "similar":     state.get("similar", []),
        "vlm_desc":    state.get("vlm_desc", ""),
    })

    action     = user_input.get("action", "save").lower()
    brand_name = user_input.get("brand_name", "").strip()

    if action == "skip" or not brand_name:
        return Command(
            goto="node_store",
            update={"confirmed_brand": "", "skipped": True},
        )

    return Command(
        goto="node_store",
        update={"confirmed_brand": brand_name, "skipped": False},
    )


def node_store(state: BrandState) -> dict:
    """
    Speichert CLIP-Embedding + Marke in sqlite-vec wenn nicht übersprungen.
    """
    if state.get("skipped", False) or not state.get("confirmed_brand", ""):
        return {"stored": False}

    image_path = state["image_path"]
    if not Path(image_path).exists():
        return {"stored": False}

    try:
        from PIL import Image as PILImage
        from shoe_brand_store import store_brand

        image = PILImage.open(image_path).convert("RGB")
        store_brand(
            image=image,
            brand_name=state["confirmed_brand"],
            source="hitl",
            confidence=1.0,
        )
        return {"stored": True}
    except Exception:
        return {"stored": False}


# ── Graph factory ─────────────────────────────────────────────────────────────

def create_brand_graph(memory: MemorySaver | None = None):
    """
    Erstellt und kompiliert den LangGraph Brand-Agenten.
    checkpointer ist Pflicht für HITL (interrupt/resume).
    """
    wf = StateGraph(BrandState)

    wf.add_node("node_classify", node_classify)
    wf.add_node("node_hitl",     node_hitl)
    wf.add_node("node_store",    node_store)

    wf.set_entry_point("node_classify")
    wf.add_edge("node_classify", "node_hitl")
    wf.add_edge("node_store",    END)

    return wf.compile(checkpointer=memory or MemorySaver())


# ── Helpers ───────────────────────────────────────────────────────────────────

def is_interrupted(result: dict) -> bool:
    return isinstance(result, dict) and "__interrupt__" in result


def get_interrupt_payload(result: dict) -> dict:
    interrupts = result.get("__interrupt__", [])
    return interrupts[0].value if interrupts else {}
