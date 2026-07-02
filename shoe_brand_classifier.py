"""
Shoe Brand Classifier — CLIP + sqlite-vec + llava:7b kombiniert

Erkennungslogik (Priorität):
  1. CLIP-Embedding → sqlite-vec find_similar() → Similarity ≥ 0.80 → "erkannt (Datenbank)"
  2. sonst → llava:7b beschreibt Schuh → Marke extrahiert → "erkannt (llava)"
  3. sonst → "nicht erkannt"

Rückgabe von classify_brand():
    {
        brand:       str    — erkannte Marke oder ""
        confidence:  float  — Similarity-Score (DB) oder 0.7 (llava-Schätzwert) oder 0.0
        source:      str    — "db" | "vlm" | "none"
        similar:     list   — Top-3 aus sqlite-vec (auch wenn kein Match)
        vlm_desc:    str    — llava-Beschreibung (leer wenn nicht aufgerufen)
    }
"""

from PIL import Image

DB_THRESHOLD = 0.80  # Similarity-Schwelle für "erkannt (Datenbank)"


def classify_brand(image: Image.Image) -> dict:
    """
    Erkennt die Schuhmarke auf einem Bild.

    Args:
        image: PIL Image (RGB oder konvertierbar)

    Returns:
        dict mit Feldern: brand, confidence, source, similar, vlm_desc
    """
    from shoe_brand_store import find_similar
    from shoe_brand_vlm import classify_brand_via_vlm

    image = image.convert("RGB")

    # Schritt 1 — sqlite-vec Ähnlichkeitssuche
    similar = find_similar(image, top_k=3)

    if similar and similar[0]["similarity"] >= DB_THRESHOLD:
        best = similar[0]
        return {
            "brand":      best["brand_name"],
            "confidence": best["similarity"],
            "source":     "db",
            "similar":    similar,
            "vlm_desc":   "",
        }

    # Schritt 2 — llava:7b als Fallback
    vlm_result = classify_brand_via_vlm(image)

    if vlm_result["available"] and vlm_result["brand"]:
        return {
            "brand":      vlm_result["brand"],
            "confidence": 0.70,  # llava liefert keinen numerischen Score
            "source":     "vlm",
            "similar":    similar,
            "vlm_desc":   vlm_result["description"],
        }

    # Schritt 3 — nicht erkannt
    return {
        "brand":      "",
        "confidence": 0.0,
        "source":     "none",
        "similar":    similar,
        "vlm_desc":   vlm_result.get("description", ""),
    }


def format_result(result: dict) -> str:
    """
    Formatiert das Klassifikationsergebnis für die Anzeige im UI.

    Beispiele:
        "Erkannt: Nike (Datenbank, 87%)"
        "Erkannt: ASICS (llava:7b)"
        "Nicht erkannt"
    """
    brand  = result.get("brand", "")
    source = result.get("source", "none")
    conf   = result.get("confidence", 0.0)

    if not brand or source == "none":
        return "Nicht erkannt"

    if source == "db":
        return f"Erkannt: {brand} (Datenbank, {conf:.0%})"
    if source == "vlm":
        return f"Erkannt: {brand} (llava:7b)"
    return f"Erkannt: {brand}"
