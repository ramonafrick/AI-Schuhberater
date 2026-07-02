"""
Shoe Brand Vector Store — sqlite-vec + CLIP image embeddings
Speichert bestätigte Schuhmarken-Embeddings für aktives Lernen.

Wie es funktioniert:
  1. Nach HITL-Bestätigung: CLIP-Embedding (512-dim) + Markenname → sqlite-vec
  2. Bei neuem Bild: find_similar() → ähnliche Einträge aus DB → Marken-Vorschlag

Embedding: openai/clip-vit-base-patch32 (512-dim, L2-normalisiert)
DB: data/shoe_brands.db
"""

import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import sqlite_vec
    _VEC_AVAILABLE = True
except ImportError:
    _VEC_AVAILABLE = False

_DB_PATH = Path(__file__).parent / "data" / "shoe_brands.db"
EMBED_DIM = 512  # CLIP ViT-B/32

# Kanonische Schreibweisen — Eingaben werden case-insensitiv dagegen geprüft.
# Quelle: offizielle Markennamen der RunningBot-Produkte + bekannte Laufschuhmarken.
_BRAND_CANONICAL: dict[str, str] = {b.lower(): b for b in [
    "ASICS", "Mizuno", "Brooks", "On", "On Running", "Hoka", "Hoka One One",
    "Salomon", "Nike", "Saucony", "New Balance",
    "Adidas", "Puma", "Reebok", "Under Armour", "Altra", "Inov-8",
    "Merrell", "Scott", "La Sportiva", "Karhu", "Diadora",
    "Converse", "Vans", "Timberland", "Birkenstock",
    "Fila", "Hummel", "Lacoste", "Hugo Boss", "Guess", "Tommy Hilfiger",
]}


def normalize_brand_name(brand: str) -> str:
    """
    Normalisiert einen Markennamen auf die kanonische Schreibweise.
    Beispiele: "asics" → "ASICS", "nike" → "Nike", "NEW BALANCE" → "New Balance"
    Unbekannte Marken werden title-cased: "puma sport" → "Puma Sport"
    """
    if not brand:
        return ""
    stripped = brand.strip()
    canonical = _BRAND_CANONICAL.get(stripped.lower())
    return canonical if canonical else stripped.title()


_processor = None
_model = None


# ── Connection helper ─────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    if _VEC_AVAILABLE:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    return conn


# ── CLIP loader (lazy, shared instance) ──────────────────────────────────────

def _load_clip():
    global _processor, _model
    if _processor is None:
        from transformers import CLIPModel, CLIPProcessor
        _processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _model.eval()
        _model.to("cpu")
    return _processor, _model


def _get_clip_embedding(image: Image.Image) -> np.ndarray:
    """Returns normalized 512-dim CLIP image embedding."""
    import torch

    processor, model = _load_clip()
    image = image.convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        vision_out = model.vision_model(pixel_values=inputs["pixel_values"])
        features = model.visual_projection(vision_out.pooler_output)
        features = features / features.norm(dim=-1, keepdim=True)
    return features[0].cpu().numpy().astype(np.float32)


# ── Schema init ───────────────────────────────────────────────────────────────

def init_tables() -> None:
    """Creates brand_knowledge and brand_vectors tables (idempotent)."""
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not _VEC_AVAILABLE:
        # Fallback: only metadata table without vector search
        with sqlite3.connect(_DB_PATH) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS brand_knowledge (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    brand_name  TEXT NOT NULL,
                    source      TEXT DEFAULT 'manual',
                    confidence  REAL DEFAULT 1.0,
                    timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
        return

    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS brand_knowledge (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                brand_name  TEXT NOT NULL,
                source      TEXT DEFAULT 'manual',
                confidence  REAL DEFAULT 1.0,
                timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS brand_vectors USING vec0(
                embedding float[{EMBED_DIM}]
            )
        """)


# ── Store ─────────────────────────────────────────────────────────────────────

def store_brand(
    image: Image.Image,
    brand_name: str,
    source: str = "hitl",
    confidence: float = 1.0,
) -> int:
    """
    Stores CLIP embedding + brand metadata for a confirmed shoe image.
    Returns new row id (or -1 if sqlite-vec unavailable).
    """
    brand_name = normalize_brand_name(brand_name)

    if not _VEC_AVAILABLE:
        with sqlite3.connect(_DB_PATH) as conn:
            cur = conn.execute(
                "INSERT INTO brand_knowledge (brand_name, source, confidence) VALUES (?,?,?)",
                (brand_name, source, confidence),
            )
            return cur.lastrowid

    embedding = _get_clip_embedding(image)
    with _get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO brand_knowledge (brand_name, source, confidence) VALUES (?,?,?)",
            (brand_name, source, confidence),
        )
        row_id = cur.lastrowid
        conn.execute(
            "INSERT INTO brand_vectors(rowid, embedding) VALUES (?,?)",
            (row_id, embedding.tobytes()),
        )
    return row_id


# ── Query ─────────────────────────────────────────────────────────────────────

def find_similar(image: Image.Image, top_k: int = 3) -> list[dict]:
    """
    Returns up to top_k most similar entries from the brand knowledge base.
    Similarity is L2 distance on unit vectors (≈ cosine distance), converted to [0, 1].
    Returns [] if no entries exist or sqlite-vec unavailable.

    Result keys: id, brand_name, source, confidence, distance, similarity
    """
    if not _VEC_AVAILABLE:
        return []

    embedding = _get_clip_embedding(image)

    try:
        with _get_conn() as conn:
            count = conn.execute("SELECT COUNT(*) FROM brand_knowledge").fetchone()[0]
            if count == 0:
                return []

            rows = conn.execute(
                f"""
                SELECT k.id, k.brand_name, k.source, k.confidence, k.timestamp, v.distance
                FROM brand_vectors v
                JOIN brand_knowledge k ON k.id = v.rowid
                WHERE v.embedding MATCH ?
                  AND k = {int(top_k)}
                ORDER BY v.distance
                """,
                (embedding.tobytes(),),
            ).fetchall()

    except Exception:
        init_tables()
        return []

    results = []
    for r in rows:
        dist = round(float(r[5]), 4)
        similarity = round(max(0.0, 1.0 - dist / 2.0), 4)
        results.append({
            "id":         r[0],
            "brand_name": r[1],
            "source":     r[2],
            "confidence": r[3],
            "timestamp":  r[4],
            "distance":   dist,
            "similarity": similarity,
        })
    return results


# ── DB Dashboard helpers ──────────────────────────────────────────────────────

def load_all_entries() -> list[dict]:
    """Returns all brand_knowledge entries ordered by newest first."""
    try:
        with sqlite3.connect(_DB_PATH) as conn:
            rows = conn.execute(
                "SELECT id, timestamp, brand_name, source, confidence "
                "FROM brand_knowledge ORDER BY id DESC"
            ).fetchall()
        return [
            {"id": r[0], "timestamp": r[1], "brand_name": r[2],
             "source": r[3], "confidence": r[4]}
            for r in rows
        ]
    except Exception:
        return []


def get_stats() -> dict:
    """Returns brand distribution stats for the dashboard chart."""
    try:
        with sqlite3.connect(_DB_PATH) as conn:
            brand_counts = conn.execute(
                "SELECT brand_name, COUNT(*) as cnt FROM brand_knowledge "
                "GROUP BY brand_name ORDER BY cnt DESC"
            ).fetchall()
            source_counts = conn.execute(
                "SELECT source, COUNT(*) as cnt FROM brand_knowledge GROUP BY source"
            ).fetchall()
            total = conn.execute("SELECT COUNT(*) FROM brand_knowledge").fetchone()[0]
        return {
            "brand_counts":  dict(brand_counts),
            "source_counts": dict(source_counts),
            "total":         total,
        }
    except Exception:
        return {"brand_counts": {}, "source_counts": {}, "total": 0}


# ── Reset ─────────────────────────────────────────────────────────────────────

def clear_store() -> None:
    """Drops and recreates all tables (used by Data tab Reset button)."""
    if not _VEC_AVAILABLE:
        with sqlite3.connect(_DB_PATH) as conn:
            conn.execute("DROP TABLE IF EXISTS brand_knowledge")
        init_tables()
        return

    with _get_conn() as conn:
        conn.execute("DROP TABLE IF EXISTS brand_knowledge")
        conn.execute("DROP TABLE IF EXISTS brand_vectors")
    init_tables()
