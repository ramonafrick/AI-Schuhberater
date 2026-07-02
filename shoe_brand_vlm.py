"""
Shoe Brand VLM Judge — llava:7b als Schuhbeschreiber + Marken-Extraktor
Wird aufgerufen wenn CLIP/sqlite-vec keine sichere Übereinstimmung findet.

Konfiguration via .env oder Umgebungsvariable:
    OLLAMA_HOST  (dynamisch gesetzt via Windows-IP-Erkennung in app_gradio.py)
"""

import base64
import os
import subprocess
from io import BytesIO

import requests
from PIL import Image

OLLAMA_VLM_MODEL = "llava:7b"

# Laufschuh-Marken — erweitert um alle RunningBot-Produkte
KNOWN_SHOE_BRANDS = [
    # RunningBot-Marken (aus products.json)
    "ASICS", "Mizuno", "Brooks", "On", "On Running", "Hoka", "Hoka One One",
    "Salomon", "Nike", "Saucony", "New Balance",
    # Weitere bekannte Laufschuhmarken
    "Adidas", "Puma", "Reebok", "Under Armour", "Altra", "Inov-8",
    "Merrell", "Scott", "La Sportiva", "Karhu", "Diadora",
    # Allgemeine Schuhmarken
    "Converse", "Vans", "Timberland", "Birkenstock",
    "Fila", "Hummel", "Lacoste", "Hugo Boss", "Guess", "Tommy Hilfiger",
]


def _get_ollama_host() -> str:
    """Dynamische Windows-Host-IP-Erkennung für WSL2."""
    host = os.getenv("OLLAMA_HOST")
    if host:
        return host.rstrip("/")
    try:
        ip = subprocess.check_output(
            "ip route show | grep default | awk '{print $3}'",
            shell=True, timeout=3,
        ).decode().strip()
        return f"http://{ip or '127.0.0.1'}:11434"
    except Exception:
        return "http://127.0.0.1:11434"


def _image_to_base64(image: Image.Image) -> str:
    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _is_model_available() -> bool:
    """Prüft ob llava:7b in Ollama verfügbar ist."""
    try:
        host = _get_ollama_host()
        resp = requests.get(f"{host}/api/tags", timeout=3)
        if resp.status_code != 200:
            return False
        models = [m["name"].split(":")[0] for m in resp.json().get("models", [])]
        return OLLAMA_VLM_MODEL.split(":")[0] in models
    except Exception:
        return False


def describe_shoe(image: Image.Image) -> dict:
    """
    Lässt llava:7b den Schuh kurz beschreiben.
    Ziel: Marken-/Modellhinweise extrahieren.

    Returns:
        dict: {description: str, available: bool}
    """
    if not _is_model_available():
        return {"description": "", "available": False}

    prompt = (
        "Describe this running shoe briefly. "
        "If you can identify the brand or model, mention it explicitly. "
        "Keep it under 25 words."
    )

    try:
        host = _get_ollama_host()
        resp = requests.post(
            f"{host}/api/generate",
            json={
                "model":  OLLAMA_VLM_MODEL,
                "prompt": prompt,
                "images": [_image_to_base64(image)],
                "stream": False,
            },
            timeout=45,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()
        return {"description": raw, "available": True}
    except Exception:
        return {"description": "", "available": False}


def extract_brand_from_desc(description: str) -> str:
    """
    Parst eine VLM-Beschreibung nach bekannten Schuhmarken.
    Gibt die gefundene Marke zurück (z.B. 'Nike') oder '' wenn keine gefunden.

    Matching-Regeln:
    - Ganzes Wort (Word-Boundary \b) um Substring-Matches zu vermeiden
    - Kurze Markennamen ≤ 3 Zeichen (z.B. "On") nur case-sensitiv matchen,
      damit gewöhnliche englische Wörter ("on the upper") nicht fälschlich
      als Marke erkannt werden
    - Längere Namen zuerst prüfen (z.B. "On Running" vor "On")
    """
    import re

    if not description:
        return ""

    # Negativsignal: VLM sagt explizit, keine Marke erkannt
    _no_brand_phrases = (
        "no visible brand", "no brand name", "no logo", "cannot identify",
        "no visible logo", "no identifiable brand",
    )
    desc_lower = description.lower()
    if any(p in desc_lower for p in _no_brand_phrases):
        return ""

    sorted_brands = sorted(KNOWN_SHOE_BRANDS, key=len, reverse=True)
    for brand in sorted_brands:
        if len(brand) <= 3:
            # Kurze Marken: case-sensitiv + Word-Boundary
            pattern = r"\b" + re.escape(brand) + r"\b"
            if re.search(pattern, description):
                return brand
        else:
            # Längere Marken: case-insensitiv + Word-Boundary
            pattern = r"\b" + re.escape(brand) + r"\b"
            if re.search(pattern, description, re.IGNORECASE):
                return brand
    return ""


def classify_brand_via_vlm(image: Image.Image) -> dict:
    """
    Kombinierter Aufruf: Schuh beschreiben + Marke extrahieren.

    Returns:
        dict:
            brand:       str   — erkannte Marke oder ""
            description: str   — llava-Beschreibung
            available:   bool  — False wenn llava nicht erreichbar
    """
    result = describe_shoe(image)
    if not result["available"]:
        return {"brand": "", "description": "", "available": False}

    brand = extract_brand_from_desc(result["description"])
    return {
        "brand":       brand,
        "description": result["description"],
        "available":   True,
    }
