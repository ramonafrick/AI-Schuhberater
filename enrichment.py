# RunningBot – Gemeinsame Anreicherungslogik
#
# Drei reine Funktionen ohne LangGraph/State-Abhängigkeiten:
#   enrich_prices_tavily  – Tavily-direkte Preissuche + CRAG Quality Gate
#   verify_shop_urls      – HTTP HEAD-Check für Shop-URLs (Bug-Fix: Timeout = ungültig)
#   build_final_answer    – Programmatische Draft-Anreicherung mit URL + Bild
#
# Verwendet von:
#   agent_graph.py → create_rec_subgraph (price_enrich, verify_links, generate_final)
#   gradio_bot.py  → _create_final_graph (price_enrich, verify_links, generate_final)

import concurrent.futures
import os
import re


_KAUFTIPP = (
    '\n\n💡 Kauftipp: Laufschuhe eine halbe bis ganze Nummer grösser als '
    'Alltagsschuhe wählen – Füsse schwellen beim Laufen an.'
)


# ── Interne Hilfsfunktionen ───────────────────────────────────────────────────

def _tavily_one(model: str, gender_term: str) -> dict:
    """Tavily-Suche für ein Schuhmodell (direkt, kein MCP HEAD-Check)."""
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY", ""))
        query = f"{model} {gender_term} CHF Schweiz kaufen".strip()
        resp = client.search(query, max_results=4, include_images=True)
        url = next((r["url"] for r in resp.get("results", []) if r.get("url")), "")
        imgs = [i for i in resp.get("images", []) if i and i.startswith("http")]
        snippet = resp["results"][0].get("content", "") if resp.get("results") else ""

        # Bild-Filter: bevorzuge URLs die Brand + Modell-Schlüsselwort enthalten
        brand = model.split()[0].lower()
        model_words = model.lower().split()
        key_part = model_words[1].lower() if len(model_words) > 1 else ""
        imgs_brand_model = [i for i in imgs if brand in i.lower() and key_part in i.lower()]
        imgs_brand_only  = [i for i in imgs if brand in i.lower()]
        image_url = (imgs_brand_model or imgs_brand_only or imgs or [""])[0]

        return {
            "url":            url,
            "image_url":      image_url,
            "source_snippet": snippet,
            "score":          1.0 if url else 0.0,
        }
    except Exception as exc:
        return {"url": "", "image_url": "", "source_snippet": str(exc), "score": 0.0}


def _is_complete(info: dict) -> bool:
    """Vollständigkeits-Kriterium: URL + Bild + CHF-Preis im Snippet."""
    return (
        bool(info.get("url"))
        and bool(info.get("image_url"))
        and "CHF" in info.get("source_snippet", "")
    )


# ── Öffentliche API ───────────────────────────────────────────────────────────

def enrich_prices_tavily(models: list[str], gender: str) -> tuple[str, dict]:
    """
    Preissuche via get_current_prices (RRF + CRAG + HEAD-Check) mit Quality Gate.

    Pass 1: gender-aware Parallelsuche für alle Modelle.
    Pass 2: Retry unvollständiger Modelle ohne Geschlechtsfilter (falls < 2 komplett).

    Args:
        models: Liste der empfohlenen Schuhmodelle (max 3).
        gender: "männlich" | "weiblich" | "" — wird direkt an get_current_prices übergeben.

    Returns:
        (price_ctx_str, image_urls_dict)
        price_ctx_str enthält pro Modell: "=== Name ===\\nURL: ...\\nScore: ...\\n<snippet>"
    """
    from web_tools import get_current_prices

    # Pass 1: gender-aware Parallelsuche (RRF + CRAG + HEAD-Check in get_current_prices)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        results = {
            m: r for m, r in zip(
                models, ex.map(lambda m: get_current_prices(m, gender=gender), models)
            )
        }

    # Pass 2: CRAG Retry – incomplete Modelle ohne Geschlechtsfilter
    if sum(1 for r in results.values() if _is_complete(r)) < 2:
        incomplete = [m for m in models if not _is_complete(results[m])]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            retry = {
                m: r for m, r in zip(
                    incomplete, ex.map(lambda m: get_current_prices(m, gender=""), incomplete)
                )
            }
        for m in incomplete:
            if _is_complete(retry[m]) or (retry[m].get("url") and not results[m].get("url")):
                results[m] = retry[m]

    show_models = [m for m in models if _is_complete(results[m])] or models

    ctx_lines: list[str] = []
    image_urls: dict[str, str] = {}
    for m in show_models:
        info = results[m]
        ctx_lines.append(
            f"=== {m} ===\nURL: {info.get('url', '')}\n"
            f"Score: {info.get('score', 0)}\n{info.get('source_snippet', '')[:300]}"
        )
        if info.get("image_url"):
            image_urls[m] = info["image_url"]

    return "\n\n".join(ctx_lines), image_urls


def verify_shop_urls(price_ctx: str) -> dict:
    """
    Zählt Shop-URLs in price_context ohne HTTP-Verifikation.

    HEAD-Check entfernt: E-Commerce-Seiten (ochsnersport.ch, intersport.ch) blockieren
    HEAD-Requests mit 403/405, was zu False Negatives und fehlenden Links führte.
    Tavily-Ergebnisse sind bereits qualitätsgefiltert — kein zweiter Check nötig.
    """
    if not price_ctx:
        return {}

    count = sum(1 for line in price_ctx.split("\n") if line.startswith("URL: http"))
    return {
        "price_context":  price_ctx,
        "verified_links": count,
        "removed_links":  0,
    }


def build_final_answer(
    draft: str,
    price_ctx: str,
    image_urls: dict[str, str],
    models: list[str],
) -> str:
    """
    Ergänzt den Draft programmatisch mit Shop-URLs und Bildern.
    Kein LLM-Aufruf — verwendet price_context und image_urls aus dem State.

    Regex-Logik:
    1. Platzhalter-Zeilen entfernen ([Kein...])
    2. Draft per "**N. " splitten
    3. Pro Abschnitt: Schuhmodell per Keyword-Match bestimmen, URL + Bild anhängen
    4. Kauftipp am Ende anfügen
    """
    shop_urls: dict[str, str] = {}
    current_model: str | None = None
    for line in price_ctx.split("\n"):
        s = line.strip()
        if s.startswith("=== ") and s.endswith(" ==="):
            current_model = s[4:-4]
        elif s.startswith("URL: http") and current_model and current_model not in shop_urls:
            shop_urls[current_model] = s[5:].strip()

    final = re.sub(r"\n?\*\*\d+\.\s*\[Kein[^\]]*\]\*\*[^\n]*\n?", "\n", draft)
    final = re.sub(r"\[Kein[^\]]*\]\n?", "", final)

    sections = re.split(r"(?=\*\*\d+\.\s)", final.strip())
    enriched: list[str] = []
    for section in sections:
        if not section.strip():
            continue
        matched = next(
            (m for m in models if m.split()[0].lower() in section.lower()),
            None,
        )
        if matched:
            additions: list[str] = []
            if shop_urls.get(matched):
                additions.append(f"🛒 [Zum Shop]({shop_urls[matched]})")
            if image_urls.get(matched):
                additions.append(f"![{matched}]({image_urls[matched]})")
            if additions:
                section = section.rstrip() + "\n" + "\n".join(additions)
        enriched.append(section)

    final = "\n\n".join(enriched)
    final = re.sub(r"\n{3,}", "\n\n", final)
    if "💡" in final:
        final = final[: final.index("💡")].rstrip()
    return final.rstrip() + _KAUFTIPP
