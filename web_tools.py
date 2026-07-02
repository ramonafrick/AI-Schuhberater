# RunningBot MCP Server
# Stellt zwei Tools über das Model Context Protocol (FastMCP) bereit:
#   - search_running_shoes: Strukturierte Produktsuche in products.json
#   - get_current_prices:   Aktuelle Preise via Tavily Web-Suche
#
# Transport: stdio (Standard, für Subprozess-Aufruf aus Agent04)
#            streamable-http auf Port 8001 (für Notebook-Demo, --http Flag)
#
# Start (stdio):  python web_tools.py
# Start (HTTP):   python web_tools.py --http

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

# ── Datenpfad ─────────────────────────────────────────────────────────────────
_PRODUCTS_PATH = Path(__file__).parent / "data" / "products.json"

# Produkte einmalig beim Serverstart laden
with open(_PRODUCTS_PATH, "r", encoding="utf-8") as _f:
    _PRODUCTS: list[dict] = json.load(_f)

# ── MCP-Server-Instanz ────────────────────────────────────────────────────────
mcp = FastMCP("RunningBot Products Server")


# ── Hilfsfunktionen ───────────────────────────────────────────────────────────
def _budget_matches(price_chf: float, budget: str | None) -> bool:
    """Prüft ob ein Preis ins Budget-Band passt."""
    if not budget:
        return True
    b = budget.lower()
    if "unter" in b or "< 120" in b or "120" in b and "–" not in b and "-" not in b:
        return price_chf < 120
    if "120" in b and ("160" in b or "–" in b or "-" in b):
        return 120 <= price_chf <= 160
    if "160" in b and ("200" in b or "–" in b or "-" in b):
        return 160 <= price_chf <= 200
    if "über" in b or "> 200" in b or "200" in b:
        return price_chf > 160  # ab 160 anzeigen bei "über CHF 200"-Intent
    return True


def _gender_matches(product_genders: list[str], gender: str | None) -> bool:
    """Prüft ob ein Produkt für das gesuchte Geschlecht geeignet ist."""
    if not gender:
        return True
    g = gender.lower()
    if "männlich" in g or "herren" in g or "mann" in g:
        return "Männer" in product_genders
    if "weiblich" in g or "damen" in g or "frau" in g:
        return "Frauen" in product_genders
    return True


def _terrain_matches(product_terrains: list[str], terrain: str | None) -> bool:
    """Prüft ob ein Produkt für den gesuchten Untergrund passt."""
    if not terrain:
        return True
    t = terrain.lower()
    # Grobe Kategorien auf Produktfelder mappen
    if "strasse" in t or "asphalt" in t:
        return any(u in ("Strasse", "Bahn", "Laufbahn") for u in product_terrains)
    if "trail" in t or "wald" in t or "berg" in t or "gelände" in t:
        return any(
            u in ("Trail", "Bergwege", "Berglauf", "Schotter", "gemischtes Gelände",
                   "technisches Gelände", "Ultratrail", "Alpenpässe")
            for u in product_terrains
        )
    if "laufbahn" in t or "bahn" in t or "stadion" in t:
        return any(u in ("Laufbahn", "Bahn") for u in product_terrains)
    return True


def _pronation_matches(product_pronation: str, pronation: str | None) -> bool:
    """Prüft ob die Pronation kompatibel ist."""
    if not pronation:
        return True
    p = pronation.lower()
    pp = product_pronation.lower()
    if "überpronation" in p or "über" in p:
        return "überpronation" in pp or "stabilität" in pp
    if "neutral" in p:
        return "neutral" in pp
    return True  # unbekannt → alles anzeigen


# ── Tool 1: Produktsuche ──────────────────────────────────────────────────────
@mcp.tool(
    description=(
        "Sucht passende Laufschuhe aus der RunningBot-Produktdatenbank. "
        "Filtert nach Geschlecht, Untergrund, Budget, Pronation und ausgeschlossenen Marken. "
        "Bevorzugt optional eine bestimmte Marke (mindestens 1 Treffer garantiert). "
        "Gibt eine Liste passender Produkte mit Name, Preis, Beschreibung und Eigenschaften zurück."
    )
)
def search_running_shoes(
    query: str = "",
    gender: str | None = None,
    terrain: str | None = None,
    budget: str | None = None,
    pronation: str | None = None,
    excluded_brands: list[str] | None = None,
    preferred_brand: str | None = None,
    max_results: int = 5,
) -> list[dict]:
    """
    Searches the running shoe product database with optional filters.

    Args:
        query:           Free-text search intent (used for relevance sorting)
        gender:          "männlich" | "weiblich" | None
        terrain:         "Strasse" | "Trail" | "Laufbahn" | None
        budget:          "unter CHF 120" | "CHF 120-160" | "CHF 160-200" | "über CHF 200" | None
        pronation:       "neutral" | "Überpronation" | "unbekannt" | None
        excluded_brands: List of brand names to exclude, e.g. ["ASICS", "Nike"]
        preferred_brand: Brand the user prefers, e.g. "Brooks" — at least 1 result guaranteed
        max_results:     Maximum number of results to return

    Returns:
        List of matching product dicts with key attributes
    """
    excluded = [b.lower() for b in (excluded_brands or [])]
    pb = preferred_brand.lower().strip() if preferred_brand else ""
    results = []

    for product in _PRODUCTS:
        name = product["name"]

        # Markenausschluss prüfen
        if any(name.lower().startswith(b) for b in excluded):
            continue

        # Pflichtfilter: Geschlecht, Untergrund, Budget, Pronation
        if not _gender_matches(product.get("geschlecht", []), gender):
            continue
        if not _terrain_matches(product.get("untergrund", []), terrain):
            continue
        if not _budget_matches(product.get("preis_chf", 0), budget):
            continue
        if not _pronation_matches(product.get("pronation", ""), pronation):
            continue

        # Relevanz-Score für Sortierung (einfaches Keyword-Matching auf query)
        score = 0
        q = query.lower()
        if product["name"].lower() in q:
            score += 3
        for keyword in q.split():
            if keyword in product.get("beschreibung", "").lower():
                score += 1

        # Bevorzugte Marke boosten
        if pb and pb in name.lower():
            score += 5

        results.append({
            "name": product["name"],
            "preis_chf": product["preis_chf"],
            "pronation": product["pronation"],
            "untergrund": product["untergrund"],
            "geschlecht": product["geschlecht"],
            "daempfung": product["daempfung"],
            "kategorie": product["kategorie"],
            "beschreibung": product["beschreibung"][:300],
            "hallux_valgus_geeignet": product["hallux_valgus_geeignet"],
            "neutralschuh": product["neutralschuh"],
            "_score": score,
        })

    # Nach Relevanz sortieren, dann nach Preis
    results.sort(key=lambda x: (-x["_score"], x["preis_chf"]))

    # Garantie: mindestens 1 Treffer der bevorzugten Marke
    if pb and not any(pb in r["name"].lower() for r in results[:max_results]):
        # Suche bestes Marken-Produkt mit lockeren Filtern (nur Geschlecht + Untergrund)
        fallback = next(
            (
                p for p in _PRODUCTS
                if pb in p["name"].lower()
                and not any(p["name"].lower().startswith(b) for b in excluded)
                and _gender_matches(p.get("geschlecht", []), gender)
                and _terrain_matches(p.get("untergrund", []), terrain)
            ),
            # Falls kein Gender/Terrain-Match: beliebiges Produkt der Marke
            next(
                (
                    p for p in _PRODUCTS
                    if pb in p["name"].lower()
                    and not any(p["name"].lower().startswith(b) for b in excluded)
                ),
                None,
            ),
        )
        if fallback:
            results.insert(0, {
                "name": fallback["name"],
                "preis_chf": fallback["preis_chf"],
                "pronation": fallback["pronation"],
                "untergrund": fallback["untergrund"],
                "geschlecht": fallback["geschlecht"],
                "daempfung": fallback["daempfung"],
                "kategorie": fallback["kategorie"],
                "beschreibung": fallback["beschreibung"][:300],
                "hallux_valgus_geeignet": fallback["hallux_valgus_geeignet"],
                "neutralschuh": fallback["neutralschuh"],
                "_score": 999,
            })

    for r in results:
        del r["_score"]  # Internes Feld aus Ausgabe entfernen

    return results[:max_results]


# ── Bekannte Schweizer Händler ────────────────────────────────────────────────
_SWISS_RETAILERS = [
    "ochsnersport", "intersport", "sportxx", "athleticum",
    "running-store", "laufshop", "breuninger",
]


def _validate_url(url: str) -> bool:
    """HTTP HEAD-Check: returns True if URL responds with status < 400."""
    if not url or not url.startswith("http"):
        return False
    try:
        import httpx as _httpx
        r = _httpx.head(url, follow_redirects=True, timeout=5)
        return r.status_code < 400
    except Exception:
        return False


# ── Tool 2: Aktuelle Preise (parallel, beste Quelle) ─────────────────────────
@mcp.tool(
    description=(
        "Sucht den besten verfügbaren Schweizer Shop-Link und Preis für ein Laufschuh-Modell. "
        "Startet 2 parallele Tavily-Suchen, validiert alle URLs, und gibt das beste Ergebnis zurück: "
        "gültiger Link + Schweizer Händler bevorzugt + Preis in Budget-Range + Produktbild."
    )
)
def get_current_prices(
    model_name: str,
    budget_max: float = 0.0,
    gender: str = "",
) -> dict:
    """
    RAG-Fusion + CRAG-Validation: 3 gender-aware parallel searches,
    Reciprocal Rank Fusion (RRF) scoring, gender validation gate.

    Strategy (Yao et al. 2023 / Adrian Raudaschl RAG-Fusion):
      1. Generate 3 query variants with gender + Swiss retailer focus
      2. Run all 3 in parallel (Multi-Query Retrieval)
      3. CRAG Validation Gate: reject results with wrong gender in URL/title
      4. RRF scoring: score = Σ 1/(rank_i + 60) across all queries
      5. Validate top candidate URL (HEAD check)
      6. Return best result: valid URL + image

    Args:
        model_name: Full shoe model name, e.g. "Hoka Speedgoat 6"
        budget_max: Max budget in CHF for price-range scoring (0 = ignore)
        gender:     "männlich" | "weiblich" | "" for gender-aware queries

    Returns:
        Dict with: model, url, image_url, source_snippet, score
    """
    import concurrent.futures as _cf
    import re as _re

    try:
        from tavily import TavilyClient
        _tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY", ""))
    except Exception as e:
        return {"model": model_name, "url": "", "image_url": "",
                "source_snippet": f"Tavily nicht verfügbar: {e}", "score": 0}

    # Geschlechts-Term für query-Einbettung (kritisch für korrekte Produktseiten)
    g = gender.lower()
    gender_term = "Herren" if "männlich" in g else ("Damen" if "weiblich" in g else "")

    # 3 Query-Varianten (RAG-Fusion Multi-Query)
    # Alle enthalten den Geschlechts-Term → verhindert falsche Geschlechts-Links
    base = f"{model_name} {gender_term}".strip()
    queries = [
        f'"{model_name}" {gender_term} CHF Schweiz kaufen'.strip(),
        f'{base} Preis CHF site:ochsnersport.ch OR site:intersport.ch OR site:sportxx.ch',
        f'{base} Laufschuh CHF bestellen Schweiz',
    ]

    def _one_search(q: str) -> tuple[list, list]:
        """Single Tavily search with image support."""
        try:
            resp = _tavily.search(
                q,
                max_results=3,
                include_images=True,
                # search_depth="basic" ist der Default und schneller als "advanced"
            )
            return resp.get("results", []), resp.get("images", [])
        except Exception:
            return [], []

    # ── Schritt 1: 3 parallele Suchen (RAG-Fusion) ───────────────────────────
    with _cf.ThreadPoolExecutor(max_workers=3) as ex:
        search_results = list(ex.map(_one_search, queries))

    # ── Schritt 2: CRAG Validation Gate ──────────────────────────────────────
    # Dokumente mit falschem Geschlecht im URL/Titel werden verworfen
    wrong_gender = ("damen" if gender_term == "Herren" else
                    "herren" if gender_term == "Damen" else "")

    def _gender_valid(result: dict) -> bool:
        """Returns False if result explicitly targets wrong gender."""
        if not wrong_gender:
            return True
        url   = result.get("url", "").lower()
        title = result.get("title", "").lower()
        # URL enthält falsches Geschlecht UND richtiges nicht → ablehnen
        if wrong_gender in url and gender_term.lower() not in url:
            return False
        if wrong_gender in title and gender_term.lower() not in title:
            return False
        return True

    # ── Schritt 3: RRF Scoring (Reciprocal Rank Fusion) ──────────────────────
    # score(doc) = Σ_i  1 / (rank_i + 60)   [k=60 Standard nach Cormack 2009]
    # Dokument das in mehreren Queries hoch rankt → höherer Score
    rrf_scores: dict[str, float] = {}   # url → rrf_score
    url_to_result: dict[str, dict] = {}
    all_images: list[str] = []

    for query_results, imgs in search_results:
        all_images.extend(imgs)
        for rank, result in enumerate(query_results):
            if not _gender_valid(result):
                continue  # CRAG Gate: falsches Geschlecht → verwerfen
            url = result.get("url", "")
            if not url:
                continue
            rrf_scores[url] = rrf_scores.get(url, 0.0) + 1.0 / (rank + 60)
            url_to_result[url] = result

    if not rrf_scores:
        return {"model": model_name, "url": "", "image_url": "",
                "source_snippet": "Kein gültiger Treffer (evtl. Geschlechtsfilter zu streng)", "score": 0}

    # ── Schritt 4: Heuristische Bonus-Scores auf RRF aufaddieren ─────────────
    # (Schweizer Händler, Preis in Range – deterministisch, kein LLM)
    final_scores: dict[str, float] = {}
    for url, rrf in rrf_scores.items():
        result  = url_to_result[url]
        content = result.get("content", "")
        bonus   = 0.0

        if any(r in url.lower() for r in _SWISS_RETAILERS):
            bonus += 0.5

        if "CHF" in content:
            bonus += 0.2

        if budget_max > 0:
            for p in _re.findall(r'CHF\s*(\d+)', content):
                if float(p) <= budget_max * 1.15:
                    bonus += 0.5
                    break

        final_scores[url] = rrf + bonus

    # Kandidaten nach Gesamtscore sortieren
    ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    ranked_urls = [url for url, _ in ranked]

    # ── Schritt 5: Alle Kandidaten-URLs parallel validieren (HEAD-Check) ─────
    # Parallel statt sequenziell → kein 5s-Timeout pro ungültiger URL
    n_workers = max(len(ranked_urls) + len(all_images), 1)
    all_check_urls = ranked_urls + [img for img in all_images if img]
    with _cf.ThreadPoolExecutor(max_workers=min(n_workers, 10)) as ex:
        all_valid = dict(zip(all_check_urls, ex.map(_validate_url, all_check_urls)))

    # Ersten gültigen Shop-Link nehmen (bereits nach Score sortiert)
    best_url    = next((u for u in ranked_urls if all_valid.get(u, False)), "")
    best_result = url_to_result.get(best_url, {})

    # ── Schritt 6: Erstes gültiges Bild ──────────────────────────────────────
    image_url = next(
        (img for img in all_images if img and all_valid.get(img, False)), ""
    )

    return {
        "model":          model_name,
        "url":            best_url,
        "image_url":      image_url,
        "source_snippet": best_result.get("content", "")[:400] if best_result else "",
        "score":          round(final_scores.get(best_url, 0.0), 3),
    }


def brand_exists_in_db(brand: str) -> bool:
    """Returns True if at least one product in the database is from this brand."""
    b = brand.lower().strip()
    return any(b in p["name"].lower() for p in _PRODUCTS)


def available_brands() -> list[str]:
    """Returns sorted list of distinct brand names in the product database."""
    seen: set[str] = set()
    brands: list[str] = []
    for p in _PRODUCTS:
        first = p["name"].split()[0]
        if first not in seen:
            seen.add(first)
            brands.append(first)
    return sorted(brands)


# ── Tool 3: Produktbild ───────────────────────────────────────────────────────
@mcp.tool(
    description=(
        "Sucht ein Produktbild für ein bestimmtes Laufschuh-Modell via Tavily Image Search. "
        "Gibt eine direkte Bild-URL zurück falls verfügbar."
    )
)
def get_shoe_image(model_name: str) -> dict:
    """
    Fetches a product image URL for a specific shoe model via Tavily.

    Args:
        model_name: Full model name, e.g. "Brooks Ghost 16"

    Returns:
        Dict with keys: model, image_url (empty string if none found)
    """
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY", ""))
        query = f"{model_name} Laufschuh"
        # include_images=True liefert direkte Bild-URLs
        response = client.search(query, max_results=1, include_images=True)
        images = response.get("images", [])
        return {
            "model": model_name,
            "image_url": images[0] if images else "",
        }
    except Exception as e:
        return {"model": model_name, "image_url": "", "error": str(e)}


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if "--http" in sys.argv:
        # HTTP-Modus für Notebook-Demo
        print("RunningBot MCP Server startet auf http://127.0.0.1:8001/mcp ...")
        mcp.run(transport="streamable-http", host="127.0.0.1", port=8001)
    else:
        # stdio-Modus (Standard) für Subprozess-Aufruf aus Agent04
        mcp.run()
