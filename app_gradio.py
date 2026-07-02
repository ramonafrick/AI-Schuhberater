#!/usr/bin/env python3
# RunningBot – Gradio App (mit Schuhmarken-Erkennung)
#
# Starten:
#   conda run -n pa-gradio python app_gradio.py
#   conda run -n pa-gradio python app_gradio.py --port 8093
#
# Tabs:
#   1. RunningBot Chat  — Schuh-Profil + Chat + Marken-Erkennung (rechts)
#   2. Active Learning  — HITL Marken-Training mit LangGraph
#   3. Data             — sqlite-vec Wissensbasis Dashboard

import argparse
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gradio as gr
import pandas as pd
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from PIL import Image

# ── Pfad-Setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from gradio_bot import GradioRunningBot, build_profile_string  # noqa: E402
from prompts import estimate_collected_score  # noqa: E402
from themes import COMBINED_CSS, GRADIO_THEME, TOGGLE_JS, TOGGLE_CLICK_JS  # noqa: E402
from shoe_brand_agent import (  # noqa: E402
    create_brand_graph,
    get_interrupt_payload,
    is_interrupted,
)
from shoe_brand_store import (  # noqa: E402
    clear_store,
    get_stats,
    init_tables,
    load_all_entries,
    normalize_brand_name,
)

# Sicherstellen dass sqlite-vec Tabellen existieren
init_tables()

_DB_PATH = ROOT / "data" / "shoe_brands.db"


# ── Konfiguration ─────────────────────────────────────────────────────────────
def _get_win_ip() -> str:
    try:
        ip = subprocess.check_output(
            "ip route show | grep default | awk '{print $3}'",
            shell=True, timeout=3,
        ).decode().strip()
        return ip or "127.0.0.1"
    except Exception:
        return "127.0.0.1"


WIN_IP          = _get_win_ip()
OLLAMA_BASE_URL = f"http://{WIN_IP}:11434"
os.environ["OLLAMA_HOST"] = OLLAMA_BASE_URL

QDRANT_PATH       = str(ROOT / "data" / "qdrant_agent")
COLLECTION_NAME   = "runningbot_agent"
CACHE_PATH        = str(ROOT / "data" / "docs_cache.pkl")
EMBED_DIM         = 1024
CHUNK_SIZE        = 800
CHUNK_OVERLAP     = 100
TOP_K_DEFAULT     = 10
MIN_SCORE_DEFAULT = 9
PORT_DEFAULT      = 8092

# ── RunningBot initialisieren ─────────────────────────────────────────────────
print(f"Initialisiere RunningBot (Ollama @ {OLLAMA_BASE_URL})...")
bot = GradioRunningBot(
    ollama_base_url=OLLAMA_BASE_URL,
    qdrant_path=QDRANT_PATH,
    collection_name=COLLECTION_NAME,
    cache_path=CACHE_PATH,
    embed_dim=EMBED_DIM,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    top_k=TOP_K_DEFAULT,
    min_score=MIN_SCORE_DEFAULT,
)
print("✓ Bot bereit")

# ── Active Learning Graph ─────────────────────────────────────────────────────
_al_memory         = MemorySaver()
_al_graph          = create_brand_graph(_al_memory)
_al_thread_counter = {"n": 0}


def _new_al_config() -> dict:
    _al_thread_counter["n"] += 1
    return {"configurable": {"thread_id": f"brand_{_al_thread_counter['n']}"}}


# ── Theme + CSS → siehe themes.py ────────────────────────────────────────────


# ── Chat-Tab Helpers ──────────────────────────────────────────────────────────

_TRACE_NUMS = ["①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧"]


def _format_steps(steps: list, working_on: str = "") -> str:
    if not steps and not working_on:
        return "Noch keine Anfrage."
    lines = []
    for i, s in enumerate(steps):
        num = _TRACE_NUMS[i] if i < len(_TRACE_NUMS) else f"({i + 1})"
        lines.append(f"{num} {s}  ✅")
    if working_on:
        n = len(steps)
        num = _TRACE_NUMS[n] if n < len(_TRACE_NUMS) else f"({n + 1})"
        lines.append(f"{num} {working_on}  ⏳")
    return "\n".join(lines)


# ── HITL-Profilfragen ─────────────────────────────────────────────────────────

_PROFILE_QUESTIONS: list[tuple[str, str]] = [
    ("gender",    "Damit ich dir den passenden Schuh empfehlen kann – bist du **männlich** oder **weiblich**?"),
    ("pronation", "Weisst du, ob du **neutral** läufst, **Überpronation** hast *(Fuss kippt nach innen)*, oder weisst du es **nicht** genau?"),
    ("terrain",   "Wo läufst du hauptsächlich – **Strasse**, **Trail** *(Gelände/Berge)* oder **Laufbahn**?"),
    ("budget",    "Was ist dein ungefähres **Budget in CHF**? *(z.B. unter 120, 120–160, 160–200, über 200)*"),
]

_ANSWERED_KW: dict[str, list[str]] = {
    "gender":    ["frau", "weiblich", "dame", "läuferin", "einsteigerin",
                  "mann", "männlich", "herr", "läufer"],
    "pronation": ["pronation", "supination", "neutral", "einknick", "plattfuss",
                  "weiss nicht", "weiß nicht", "weiss es nicht", "weiß es nicht",
                  "keine ahnung", "unbekannt"],
    "terrain":   ["strasse", "trail", "gelände", "bahn", "laufbahn", "asphalt", "wald", "offroad"],
    "budget":    ["chf", "franken", "budget", "€"],
}

_FAQ_KW_HITL: list[str] = [
    "was ist", "was sind", "was bedeutet", "was heisst", "was macht",
    "wie funktioniert", "wie wirkt", "wie erkenne", "wie viele", "wie lange", "wie oft",
    "erkläre", "erklär",
    "unterschied", "vergleich",
    "warum", "weshalb", "wieso",
    "wann brauche", "wann sollte",
    "kann ich", "muss ich", "sollte ich",
    "was passiert", "welche vorteile", "welche nachteile",
]

_REC_KW_HITL: list[str] = [
    "ich suche", "ich brauche", "ich möchte", "ich will",
    "suche einen", "suche ein", "suche schuhe", "suche laufschuh",
    "empfehlung", "empfiehlst du mir", "empfehle mir",
    "welchen schuh empfiehlst", "welche schuhe empfiehlst", "welches modell empfiehlst",
    "hilf mir", "helfe mir", "kannst du mir",
    "neuen schuh", "neue schuhe",
]


def _answered_in_text(key: str, text: str) -> bool:
    txt = text.lower()
    if key == "budget":
        return any(w in txt for w in _ANSWERED_KW[key]) or any(c.isdigit() for c in txt)
    return any(w in txt for w in _ANSWERED_KW.get(key, []))


def _is_faq_request(msg: str) -> bool:
    return any(kw in msg.lower() for kw in _FAQ_KW_HITL)


def _is_rec_request(msg: str) -> bool:
    """True wenn die Nachricht erkennbar eine Schuhempfehlung anfragt."""
    return any(kw in msg.lower() for kw in _REC_KW_HITL)


def _next_missing_question(answers: dict, all_text: str) -> tuple[str, str] | None:
    """Gibt (key, Fragetext) für das nächste unbeantwortete Profilmerkmal zurück, sonst None."""
    for key, question in _PROFILE_QUESTIONS:
        if key not in answers and not _answered_in_text(key, all_text):
            return key, question
    return None


def _build_profile_from_answers(answers: dict, initial_msg: str) -> str:
    """Baut einen kombinierten Profil-String aus HITL-Antworten und Erstmeldung."""
    parts = [initial_msg] if initial_msg else []
    for key, _ in _PROFILE_QUESTIONS:
        if key in answers:
            parts.append(answers[key])
    return " | ".join(parts) if parts else "Laufschuh-Empfehlung"


# ── Session-Profil-Memory Helpers ─────────────────────────────────────────────

def _extract_gender_from_text(text: str) -> str | None:
    t = text.lower()
    if any(w in t for w in ["frau", "weiblich", "dame", "läuferin", "einsteigerin", "damen"]):
        return "Weiblich"
    if any(w in t for w in ["mann", "männlich", "herr", "läufer", "herren"]):
        return "Männlich"
    return None


def _extract_pronation_from_text(text: str) -> str | None:
    t = text.lower()
    if any(w in t for w in ["überpronation", "über pronation", "einknick", "plattfuss"]):
        return "Überpronation"
    if "supination" in t:
        return "Supination"
    if "neutral" in t:
        return "Neutral"
    if any(w in t for w in ["weiss es nicht", "weiß es nicht", "weiss nicht", "weiß nicht", "keine ahnung"]):
        return "Weiss nicht"
    return None


def _update_pm(pm: dict, answers: dict, text: str = "") -> dict:
    """Aktualisiert Profile-Memory mit Geschlecht/Pronation aus HITL-Antworten oder Freitext."""
    new_pm = dict(pm)
    for key, extractor in [("gender", _extract_gender_from_text),
                            ("pronation", _extract_pronation_from_text)]:
        if key in answers and answers[key]:
            val = extractor(str(answers[key]))
            if val:
                new_pm[key] = val
                continue
        if not new_pm.get(key) and text:
            val = extractor(text)
            if val:
                new_pm[key] = val
    return new_pm


def _profile_label_md(pm: dict) -> str:
    parts = []
    if pm.get("gender"):
        parts.append(pm["gender"])
    if pm.get("pronation"):
        parts.append(pm["pronation"])
    if parts:
        return "**Gespeichertes Profil:** " + " · ".join(parts)
    return "*Gespeichertes Profil: —*"


# ── Active Learning Helpers ───────────────────────────────────────────────────

def _format_similar_brands(similar: list) -> str:
    if not similar:
        return ""
    lines = ["Ähnliche Einträge aus Wissensbasis:"]
    for s in similar:
        lines.append(
            f"  • {s['brand_name']}  (Ähnlichkeit: {s['similarity']:.0%}, Quelle: {s['source']})"
        )
    return "\n".join(lines)


def _build_al_trace(
    classify_done: bool = False,
    classify_result: str = "",
    hitl_status: str = "pending",
    store_status: str = "pending",
    confirmed_brand: str = "",
    stored: bool = False,
) -> str:
    n1 = f"① node_classify  {'✅' if classify_done else '⏳'}  {classify_result or 'läuft...'}"

    if not classify_done:
        return n1

    if hitl_status == "waiting":
        n2 = "② node_hitl      ⏳  Warte auf Bestätigung..."
        n3 = "③ node_store     ○"
        return f"{n1}\n{n2}\n{n3}"

    if hitl_status == "done":
        if confirmed_brand:
            n2 = f"② node_hitl      ✅  Marke bestätigt: {confirmed_brand}"
        else:
            n2 = "② node_hitl      ✅  Übersprungen"
        n3 = f"③ node_store     {'✅  Embedding gespeichert' if stored else '✅  Übersprungen'}"
        return f"{n1}\n{n2}\n{n3}"

    return n1


# ── Active Learning Handlers ──────────────────────────────────────────────────

def process_brand_image(image_path: str, al_state: dict):
    """
    Generator — startet den LangGraph Brand-Agenten.
    Yields 5 Werte: status_txt, hitl_panel visibility, brand_prefill, hint_txt, al_state, trace_txt
    """
    if not image_path:
        yield (
            "Kein Bild ausgewählt.",
            gr.update(visible=False), "", "", al_state,
            "Noch kein Durchlauf gestartet.",
            gr.update(visible=False),
        )
        return

    yield (
        "Analysiere Bild... (CLIP + sqlite-vec + llava:7b laufen, bitte warten)",
        gr.update(visible=False), "", "", al_state,
        "① node_classify  ⏳  CLIP + sqlite-vec + llava:7b laufen...\n② node_hitl      ○\n③ node_store     ○",
        gr.update(visible=False),
    )

    config   = _new_al_config()
    al_state = {"config": config, "interrupt_payload": None}

    result = _al_graph.invoke(
        {"image_path": image_path},
        config=config,
    )

    if is_interrupted(result):
        payload  = get_interrupt_payload(result)
        al_state["interrupt_payload"] = payload

        brand       = payload.get("brand", "")
        confidence  = payload.get("confidence", 0.0)
        source      = payload.get("source", "none")
        similar     = payload.get("similar", [])
        vlm_desc    = payload.get("vlm_desc", "")

        # Klassifikations-Zusammenfassung für Trace
        if source == "db":
            classify_result = f"Marke '{brand}' (Datenbank, {confidence:.0%})"
        elif source == "vlm":
            classify_result = f"Marke '{brand}' (llava:7b)"
        else:
            classify_result = "Keine Übereinstimmung gefunden"

        trace = _build_al_trace(
            classify_done=True,
            classify_result=classify_result,
            hitl_status="waiting",
        )

        # Hinweistext aufbauen
        hint_parts = []
        if vlm_desc:
            hint_parts.append(f"llava:7b: \"{vlm_desc}\"")
        similar_text = _format_similar_brands(similar)
        if similar_text:
            hint_parts.append(similar_text)
        hint = "\n\n".join(hint_parts)

        status = f"CLIP/DB: {classify_result} → HITL"
        yield (
            status,
            gr.update(visible=True),
            brand,
            hint,
            al_state,
            trace,
            gr.update(visible=True),
        )
        return

    # Sollte nicht vorkommen (Graph hat immer HITL)
    yield (
        "Verarbeitung abgeschlossen.",
        gr.update(visible=False), "", "", al_state,
        "Fertig.",
        gr.update(visible=False),
    )


def on_brand_confirm(brand_name: str, al_state: dict):
    """HITL Bestätigung — Marke speichern."""
    brand_name = normalize_brand_name((brand_name or "").strip())
    if not brand_name:
        return (
            "Bitte Marke eingeben.",
            gr.update(visible=True), al_state,
            "② node_hitl  ⚠️  Kein Markenname eingegeben.",
            gr.update(visible=True),
        )

    config  = al_state.get("config")
    payload = al_state.get("interrupt_payload", {})

    _al_graph.invoke(
        Command(resume={"action": "save", "brand_name": brand_name}),
        config=config,
    )

    classify_result = _classify_result_from_payload(payload)
    trace = _build_al_trace(
        classify_done=True,
        classify_result=classify_result,
        hitl_status="done",
        confirmed_brand=brand_name,
        stored=True,
    )
    return (
        f"Gespeichert: '{brand_name}' — Embedding in Wissensbasis.",
        gr.update(visible=False), al_state,
        trace,
        gr.update(visible=False),
    )


def on_brand_skip(al_state: dict):
    """HITL Überspringen — Bild nicht speichern."""
    config  = al_state.get("config")
    payload = al_state.get("interrupt_payload", {})

    _al_graph.invoke(
        Command(resume={"action": "skip", "brand_name": ""}),
        config=config,
    )

    classify_result = _classify_result_from_payload(payload)
    trace = _build_al_trace(
        classify_done=True,
        classify_result=classify_result,
        hitl_status="done",
        confirmed_brand="",
        stored=False,
    )
    return (
        "Übersprungen — Bild nicht gespeichert.",
        gr.update(visible=False), al_state,
        trace,
        gr.update(visible=False),
    )


def _classify_result_from_payload(payload: dict) -> str:
    brand  = payload.get("brand", "")
    source = payload.get("source", "none")
    conf   = payload.get("confidence", 0.0)
    if source == "db":
        return f"Marke '{brand}' (Datenbank, {conf:.0%})"
    if source == "vlm" and brand:
        return f"Marke '{brand}' (llava:7b)"
    return "Keine Übereinstimmung gefunden"


# ── Tab 1: Brand Detection (rechtes Panel) ────────────────────────────────────

def on_detect_brand(image_path: str) -> tuple[str, str]:
    """Schnelle Marken-Erkennung für das rechte Panel im Chat-Tab.
    Gibt (Ergebnis-Text, Markenname für Textbox) zurück.
    """
    if not image_path:
        return "Bitte zuerst ein Schuhbild hochladen.", ""
    try:
        from shoe_brand_classifier import classify_brand, format_result
        image  = Image.open(image_path).convert("RGB")
        result = classify_brand(image)
        brand  = normalize_brand_name(result.get("brand", ""))
        return format_result(result), brand
    except Exception as e:
        return f"Fehler: {e}", ""


# ── Tab 3: Data Dashboard ─────────────────────────────────────────────────────

def load_brand_dashboard():
    """Lädt Wissensbasis aus sqlite-vec und erstellt DataFrame + Diagramm."""
    _empty = pd.DataFrame(columns=["id", "timestamp", "brand_name", "source", "confidence"])

    try:
        entries = load_all_entries()
        if not entries:
            df = _empty
        else:
            df = pd.DataFrame(entries)

        stats = get_stats()
        brand_counts  = stats["brand_counts"]

        fig, ax = plt.subplots(figsize=(8, 4))

        if brand_counts:
            brands = list(brand_counts.keys())
            counts = list(brand_counts.values())
            bars = ax.bar(brands, counts, color="#00cc6a")
            ax.bar_label(bars)
            ax.set_title("Marken-Verteilung")
            ax.set_xlabel("Marke")
            ax.set_ylabel("Anzahl Einträge")
            ax.tick_params(axis="x", rotation=30)
        else:
            ax.text(0.5, 0.5, "Noch keine Daten",
                    ha="center", va="center", fontsize=12)
            ax.axis("off")

        plt.tight_layout()
        result_fig = fig
        plt.close(fig)
        return df, result_fig

    except Exception as e:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, f"Fehler: {e}", ha="center", va="center",
                fontsize=10, color="red")
        ax.axis("off")
        plt.tight_layout()
        result_fig = fig
        plt.close(fig)
        return _empty, result_fig


def reset_brand_db():
    """Löscht die gesamte Wissensbasis und setzt den Graph-Speicher zurück."""
    global _al_memory, _al_graph, _al_thread_counter

    clear_store()

    _al_memory         = MemorySaver()
    _al_graph          = create_brand_graph(_al_memory)
    _al_thread_counter = {"n": 0}

    df, fig = load_brand_dashboard()
    return "Reset erfolgreich — Wissensbasis geleert.", df, fig


# ══════════════════════════════════════════════════════════════════════════════
# Gradio Interface
# ══════════════════════════════════════════════════════════════════════════════
with gr.Blocks(title="RunningBot 🏃") as demo:

    thread_id_st      = gr.State(value=str(uuid4()))
    bot_state_st      = gr.State(value={"phase": "idle", "q_index": 0, "answers": {}, "initial_msg": "", "last_asked_key": None})
    profile_memory_st = gr.State(value={})

    with gr.Row(elem_id="header-row"):
        with gr.Column(scale=10):
            gr.Markdown(
                "# 🏃 RunningBot – Gradio Multi-Agent\n\n"
                "*Personalisierte Laufschuh-Beratung für den Schweizer Markt*\n\n"
                "| 🧭 Supervisor | 📚 FAQ Agent | 👟 Recommendation Agent |",
                elem_id="main-header",
            )
        with gr.Column(scale=0, min_width=80):
            theme_btn = gr.Button(
                "☀ / 🌙",
                variant="secondary",
                size="sm",
                elem_id="theme-toggle-btn",
            )

    with gr.Tabs():

        # ══════════════════════════════════════════════════════════════════════
        # Tab 1: RunningBot Chat
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("RunningBot Chat"):
            with gr.Row(equal_height=False):

                # ── Linkes Panel: Schuh-Profil ─────────────────────────────
                with gr.Column(scale=1, min_width=260):
                    gr.Markdown("## 👟 Schuh-Profil")
                    profile_label = gr.Markdown(value="*Gespeichertes Profil: —*", elem_classes=["profile-memory-label"])
                    gr.Markdown(
                        "*Wähle deine Eigenschaften und klicke **Schuh suchen** — "
                        "oder schreibe direkt im Chat.*"
                    )
                    gender_radio    = gr.Radio(
                        ["Männlich", "Weiblich"],
                        label="Geschlecht", value=None, interactive=True,
                    )
                    pronation_radio = gr.Radio(
                        ["Neutral", "Überpronation", "Weiss nicht"],
                        label="Pronation (Fussabrollung)", value=None, interactive=True,
                    )
                    terrain_radio   = gr.Radio(
                        ["Strasse", "Trail", "Laufbahn"],
                        label="Untergrund", value=None, interactive=True,
                    )
                    budget_radio    = gr.Radio(
                        ["< CHF 120", "CHF 120–160", "CHF 160–200", "> CHF 200"],
                        label="Budget (CHF)", value=None, interactive=True,
                    )
                    brand_textbox = gr.Textbox(
                        label="Marke (optional)",
                        placeholder="z.B. Nike, ASICS, Brooks...",
                        interactive=True,
                        value="",
                    )
                    search_btn = gr.Button("👟 Schuh suchen", variant="primary", size="lg")
                    reset_btn  = gr.Button("🔄 Neu starten",  variant="secondary", size="sm")

                    with gr.Group(elem_id="rag-params"):
                        gr.Markdown("## ⚙️ Parameter")
                        top_k_slider     = gr.Slider(
                            1, 20, value=TOP_K_DEFAULT, step=1,
                            label="Top-k Kandidaten – Retrieval (1–20)", interactive=True,
                        )
                        min_score_slider = gr.Slider(
                            1, 19, value=MIN_SCORE_DEFAULT, step=1,
                            label="Min. Score – Gesprächsfluss (1–19)", interactive=True,
                        )

                    gr.Markdown(
                        "**Optimierte Konfiguration** *(Notebook 03)*\n\n"
                        "| Parameter | Wert |\n|-----------|------|\n"
                        "| Chunk Size | 800 |\n| Overlap | 100 |\n"
                        "| Embedding | bge-m3 (1024d) |\n| LLM | qwen3:latest |\n"
                        "| Recall@10 | 0.6219 |\n",
                        elem_id="opt-config",
                    )

                # ── Mittleres Panel: Chat ──────────────────────────────────
                with gr.Column(scale=3):
                    _avatar = str(ROOT / "public" / "avatars" / "bot.png") \
                        if (ROOT / "public" / "avatars" / "bot.png").exists() else None
                    chatbot = gr.Chatbot(
                        value=[], label="RunningBot Chat", height=730,
                        render_markdown=True,
                        sanitize_html=False,
                        avatar_images=(None, _avatar),
                    )
                    msg_input = gr.Textbox(
                        placeholder="Frage stellen oder Schuhanforderungen beschreiben...",
                        label="", lines=3, container=False, interactive=True,
                        elem_id="msg-input",
                    )
                    with gr.Row():
                        cancel_btn = gr.Button("⏹ Abbrechen", variant="stop",    size="lg",
                                               visible=False, scale=1)
                        send_btn   = gr.Button("Senden",       variant="primary", size="lg",
                                               scale=1)

                    workflow_md = gr.Textbox(
                        label="LangGraph Execution Trace",
                        interactive=False,
                        lines=3,
                        value="Noch keine Anfrage.",
                        container=False,
                        show_label=True,
                        elem_id="trace-box",
                    )

                # ── Rechtes Panel: Schuh erkennen ──────────────────────────
                with gr.Column(scale=1, min_width=220):
                    gr.Markdown("## 🔍 Schuh erkennen")
                    shoe_image_input = gr.Image(
                        label="Schuhbild hochladen oder Kamera",
                        type="filepath",
                        sources=["upload", "webcam"],
                    )
                    detect_brand_btn = gr.Button(
                        "Marke ermitteln", variant="primary",
                    )
                    brand_result_txt = gr.Textbox(
                        label="Ergebnis",
                        interactive=False,
                        value="",
                        placeholder="Erkannte Marke erscheint hier",
                        lines=2,
                    )

        # ══════════════════════════════════════════════════════════════════════
        # Tab 2: Active Learning Brands
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("Active Learning Brands"):
            gr.Markdown(
                "Lade ein Schuhbild hoch → **CLIP + sqlite-vec** sucht ähnliche Einträge → "
                "**llava:7b** beschreibt den Schuh → **HITL**: Marke bestätigen oder korrigieren → "
                "Embedding in Wissensbasis speichern."
            )
            al_state = gr.State({})

            with gr.Row():
                with gr.Column(scale=1):
                    al_image_input = gr.Image(
                        label="Schuhbild",
                        type="filepath",
                        sources=["upload", "webcam"],
                    )
                    al_process_btn = gr.Button("Verarbeiten", variant="primary")

                with gr.Column(scale=2):
                    al_status_txt = gr.Textbox(
                        label="Status",
                        interactive=False,
                        value="Bereit — bitte Schuhbild hochladen",
                    )

            al_trace_txt = gr.Textbox(
                label="LangGraph Execution Trace",
                interactive=False,
                lines=4,
                value="Noch kein Durchlauf gestartet.",
            )

            # HITL Panel — erscheint nach Klassifikation
            with gr.Group(visible=False) as al_hitl_panel:
                gr.Markdown("### Marke bestätigen")

                al_hint_txt = gr.Textbox(
                    label="Hinweise (llava:7b + ähnliche Einträge aus Wissensbasis)",
                    interactive=False,
                    lines=4,
                    value="",
                )
                al_brand_input = gr.Textbox(
                    label="Schuhmarke (bestätigen oder korrigieren)",
                    placeholder="z.B. Nike, ASICS, Brooks, ON...",
                    interactive=True,
                )

            with gr.Row(visible=False) as al_btn_row:
                al_save_btn = gr.Button(
                    "💾 Speichern & lernen", variant="primary", scale=2,
                )
                al_skip_btn = gr.Button(
                    "⏭ Überspringen", variant="secondary", scale=1,
                )

            # Events — Active Learning Tab
            al_process_btn.click(
                fn=process_brand_image,
                inputs=[al_image_input, al_state],
                outputs=[
                    al_status_txt, al_hitl_panel,
                    al_brand_input, al_hint_txt,
                    al_state, al_trace_txt,
                    al_btn_row,
                ],
            )
            al_save_btn.click(
                fn=on_brand_confirm,
                inputs=[al_brand_input, al_state],
                outputs=[al_status_txt, al_hitl_panel, al_state, al_trace_txt, al_btn_row],
            )
            al_skip_btn.click(
                fn=on_brand_skip,
                inputs=[al_state],
                outputs=[al_status_txt, al_hitl_panel, al_state, al_trace_txt, al_btn_row],
            )

        # ══════════════════════════════════════════════════════════════════════
        # Tab 3: Data
        # ══════════════════════════════════════════════════════════════════════
        with gr.Tab("Data"):
            gr.Markdown(
                "Alle bestätigten Schuhmarken aus `shoe_brands.db` — "
                "Klick auf **Aktualisieren** nach jedem neuen Durchlauf."
            )
            with gr.Row():
                data_refresh_btn = gr.Button("Aktualisieren",          variant="primary")
                data_reset_btn   = gr.Button("Reset (alles löschen)",  variant="stop")

            data_reset_status = gr.Textbox(
                label="Reset-Status", interactive=False, visible=False,
            )

            with gr.Row():
                data_table = gr.Dataframe(
                    label="Wissensbasis — Einträge",
                    wrap=True,
                    interactive=False,
                )
            with gr.Row():
                data_chart = gr.Plot(label="Statistiken")

            data_refresh_btn.click(
                fn=load_brand_dashboard,
                outputs=[data_table, data_chart],
            )
            data_reset_btn.click(
                fn=reset_brand_db,
                outputs=[data_reset_status, data_table, data_chart],
            ).then(
                fn=lambda: gr.update(visible=True),
                outputs=[data_reset_status],
            )

    # ── Chat-Tab Event-Verdrahtung ────────────────────────────────────────────

    _OUT = [chatbot, msg_input, bot_state_st, workflow_md, send_btn, search_btn,
            profile_memory_st, profile_label, cancel_btn]

    _IDLE_ST = {"phase": "idle", "q_index": 0, "answers": {}, "initial_msg": "", "last_asked_key": None}

    def _make(history, ci, state, steps=None, active=True, pm=None):
        pm_val  = pm if pm is not None else gr.update()
        lbl_val = _profile_label_md(pm) if pm is not None else gr.update()
        return (
            history,
            gr.update(value=ci, interactive=active),
            state,
            gr.update() if steps is None else steps,
            gr.update(interactive=active),
            gr.update(interactive=active),
            pm_val,
            lbl_val,
            gr.update(visible=not active),  # cancel_btn: sichtbar wenn Query läuft
        )

    def _run(event_gen, history, state, tid="", ci="", pm=None):
        """Bot-Events verarbeiten; Draft wird automatisch bestätigt wenn tid angegeben."""
        steps = []
        for ev in event_gen:
            t = ev.get("type")
            if t == "working":
                lbl = ev.get("label", "⏳")
                yield _make(history, ci, state, _format_steps(steps, lbl), False)
            elif t == "step":
                steps.append(ev["label"])
                yield _make(history, ci, state, _format_steps(steps), False)
            elif t == "draft":
                steps = ev.get("steps", steps)
                steps.append("✅ Empfehlung generiert")
                yield _make(history, ci, state,
                            _format_steps(steps, "💰 Preise + Links werden geladen..."),
                            False)
                if tid:
                    yield from _run(bot.hitl_approve(tid), history, state, "", ci, pm=pm)
                return
            elif t == "answer":
                steps = ev.get("steps", steps)
                history = history + [{"role": "assistant", "content": ev["content"]}]
                yield _make(history, ci, _IDLE_ST, _format_steps(steps), pm=pm)
                return
            elif t in ("error", "aborted"):
                history = history + [{"role": "assistant", "content": ev["content"]}]
                yield _make(history, ci, _IDLE_ST, _format_steps(steps), pm=pm)
                return

    def on_send(msg, history, tid, st, pm, tk, ms):
        if not msg or not msg.strip():
            yield _make(history, msg, st)
            return

        tid = str(uuid4())  # frische Thread-ID pro Request — verhindert MemorySaver-Akkumulation

        phase    = st.get("phase", "idle")
        answers  = dict(st.get("answers", {}))
        q_index  = st.get("q_index", 0)
        init_msg = st.get("initial_msg", "")
        last_key = st.get("last_asked_key")

        history = history + [{"role": "user", "content": msg}]

        if phase == "questioning":
            # Antwort auf die zuletzt gestellte Frage (per key, nicht per Index) speichern
            if last_key:
                answers[last_key] = msg

            all_text    = (init_msg + " " + " ".join(answers.values())).strip()
            score       = estimate_collected_score([{"role": "user", "content": all_text}])
            nxt         = _next_missing_question(answers, all_text)
            rounds_done = q_index

            max_rounds = 2 if int(ms) <= 9 else (3 if int(ms) <= 14 else 4)
            if score >= int(ms) or rounds_done >= max_rounds or nxt is None:
                # Genug Infos → empfehlen und Profile-Memory aktualisieren
                profile = _build_profile_from_answers(answers, init_msg)
                new_pm  = _update_pm(pm, answers)
                history = history + [{"role": "assistant",
                    "content": "Super, ich habe alle wichtigen Infos! Einen Moment…"}]
                yield _make(history, "", _IDLE_ST,
                            _format_steps([], "🔄 Empfehlung wird erstellt..."), False,
                            pm=new_pm)
                yield from _run(bot.chat(profile, tid, int(tk), int(ms)), history, _IDLE_ST, tid,
                                pm=new_pm)
            else:
                # Nächste Frage stellen
                key, question = nxt
                history = history + [{"role": "assistant", "content": question}]
                new_st  = {"phase": "questioning", "q_index": q_index + 1,
                           "answers": answers, "initial_msg": init_msg,
                           "last_asked_key": key}
                yield _make(history, "", new_st,
                            f"Profilfrage {q_index + 1} / {len(_PROFILE_QUESTIONS)}")

        else:  # phase == "idle"
            score = estimate_collected_score([{"role": "user", "content": msg}])

            if score >= int(ms):
                # Genug Info direkt im ersten Satz → sofort empfehlen
                new_pm = _update_pm(pm, {}, msg)
                yield _make(history, "", _IDLE_ST,
                            _format_steps([], "🔄 Supervisor klassifiziert..."), False,
                            pm=new_pm)
                yield from _run(bot.chat(msg, tid, int(tk), int(ms)), history, _IDLE_ST, tid,
                                pm=new_pm)

            elif not _is_faq_request(msg) and _is_rec_request(msg):
                # Empfehlungsanfrage mit fehlenden Infos → HITL-Fragemodus starten
                # Geschlecht + Pronation aus Profile-Memory vorbelegen
                initial_answers = {k: v for k, v in pm.items()
                                   if k in ("gender", "pronation") and v}
                nxt = _next_missing_question(initial_answers, msg)
                if nxt is None:
                    # Alles bekannt (pm + msg reichen aus) → direkt empfehlen
                    profile = _build_profile_from_answers(initial_answers, msg)
                    new_pm  = _update_pm(pm, initial_answers, msg)
                    yield _make(history, "", _IDLE_ST,
                                _format_steps([], "🔄 Empfehlung wird erstellt..."), False,
                                pm=new_pm)
                    yield from _run(bot.chat(profile, tid, int(tk), int(ms)), history, _IDLE_ST,
                                    tid, pm=new_pm)
                else:
                    key, question = nxt
                    intro = (
                        "Gerne helfe ich dir beim Finden des passenden Laufschuhs! "
                        "Ich stelle kurz ein paar Fragen.\n\n" + question
                    )
                    history = history + [{"role": "assistant", "content": intro}]
                    new_st  = {"phase": "questioning", "q_index": 1,
                               "answers": initial_answers, "initial_msg": msg,
                               "last_asked_key": key}
                    yield _make(history, "", new_st,
                                f"Profilfrage 1 / {len(_PROFILE_QUESTIONS)}")

            else:
                # FAQ, allgemeine Fragen, Begrüssungen → Agent übernimmt
                yield _make(history, "", st,
                            _format_steps([], "🔄 Antwort wird geladen..."), False)
                yield from _run(bot.chat(msg, tid, int(tk), int(ms)), history, st, "")

    def on_quick_search(g, p, t, b, brand, history, tid, st, pm, tk, ms):
        tid = str(uuid4())  # frische Thread-ID pro Request — verhindert MemorySaver-Akkumulation
        # Geschlecht + Pronation aus Quick-Select ins Profile-Memory übernehmen
        new_pm = dict(pm)
        if g:
            new_pm["gender"] = g
        if p:
            new_pm["pronation"] = p
        prof    = build_profile_string(g, p, t, b, brand)
        history = history + [{"role": "user",
            "content": f"🔍 **Schuh-Suche via Profil**\n{prof}"}]
        yield _make(history, "", _IDLE_ST,
                    _format_steps([], "🔄 Suche gestartet..."), False,
                    pm=new_pm)
        yield from _run(
            bot.quick_search(g, p, t, b, tid, int(tk), int(ms), brand=brand),
            history, _IDLE_ST, tid,
            pm=new_pm,
        )

    def on_cancel():
        """Laufende Anfrage abbrechen — MemorySaver bleibt, neues thread_id für sauberen State."""
        return (
            gr.update(interactive=True),  # msg_input
            _IDLE_ST,                     # bot_state_st
            str(uuid4()),                 # thread_id_st — neuer Thread, alter bleibt in MemorySaver
            "⏹ Abgebrochen — bereit für neue Anfrage.",  # workflow_md
            gr.update(interactive=True),  # send_btn
            gr.update(interactive=True),  # search_btn
            gr.update(visible=False),     # cancel_btn
        )

    def on_reset():
        return (
            [], "",
            {"phase": "idle", "q_index": 0, "answers": {}, "initial_msg": "", "last_asked_key": None},
            str(uuid4()),
            "Noch keine Anfrage.",
            gr.update(interactive=True), gr.update(interactive=True),
            None, None, None, None, None,
            {},   # profile_memory_st leeren
            "",   # profile_label leeren
            gr.update(visible=False),  # cancel_btn
        )

    # Events — Chat-Tab
    _si = [msg_input, chatbot, thread_id_st, bot_state_st, profile_memory_st,
           top_k_slider, min_score_slider]
    _CANCEL_OUT = [msg_input, bot_state_st, thread_id_st, workflow_md,
                   send_btn, search_btn, cancel_btn]

    send_event   = send_btn.click(fn=on_send, inputs=_si, outputs=_OUT)
    input_event  = msg_input.submit(fn=on_send, inputs=_si, outputs=_OUT)
    search_event = search_btn.click(
        fn=on_quick_search,
        inputs=[gender_radio, pronation_radio, terrain_radio, budget_radio,
                brand_textbox,
                chatbot, thread_id_st, bot_state_st, profile_memory_st,
                top_k_slider, min_score_slider],
        outputs=_OUT,
    )

    cancel_btn.click(
        fn=on_cancel,
        inputs=[],
        outputs=_CANCEL_OUT,
        cancels=[send_event, input_event, search_event],
    )

    reset_btn.click(
        fn=on_reset,
        inputs=[],
        outputs=[
            chatbot, msg_input, bot_state_st, thread_id_st,
            workflow_md,
            send_btn, search_btn,
            gender_radio, pronation_radio, terrain_radio, budget_radio,
            brand_textbox,
            profile_memory_st, profile_label,
            cancel_btn,
        ],
    )

    # Event — rechtes Panel: Marke ermitteln
    # brand_textbox bekommt den Wert via .then() ohne Progress-Anzeige
    _brand_name_st = gr.State("")
    detect_brand_btn.click(
        fn=on_detect_brand,
        inputs=[shoe_image_input],
        outputs=[brand_result_txt, _brand_name_st],
    ).then(
        fn=lambda x: x,
        inputs=[_brand_name_st],
        outputs=[brand_textbox],
        show_progress="hidden",
    )

    # Event — Theme Toggle (reines Client-Side JS, kein Python-Roundtrip)
    theme_btn.click(fn=None, js=TOGGLE_CLICK_JS)


# ══════════════════════════════════════════════════════════════════════════════
# Start
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RunningBot Gradio App")
    parser.add_argument("--port",  type=int, default=PORT_DEFAULT, help="Port (default: 8092)")
    parser.add_argument("--share", action="store_true",            help="Öffentlicher Gradio-Link")
    parser.add_argument("--host",  type=str, default="0.0.0.0",   help="Host (default: 0.0.0.0)")
    args = parser.parse_args()

    print(f"✓ RunningBot Gradio → http://localhost:{args.port}")
    demo.queue()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=False,
        theme=GRADIO_THEME,
        css=COMBINED_CSS,
        js=TOGGLE_JS,
    )
