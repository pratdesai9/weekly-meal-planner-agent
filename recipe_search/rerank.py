"""Expiry-aware re-ranking: plain Python, no API calls.

Pinecone finds recipes that are *similar* to what you asked for. This step
re-orders them so recipes using your soonest-expiring items come first.
"""
from datetime import date

from langchain_core.documents import Document


def _base_name(name: str) -> str:
    """'Jain Style Corn Palak - Jain Style Corn Palak (Recipe In Hindi)' -> 'jain style corn palak'."""
    n = name.lower().replace("(recipe in hindi)", "").split(" - ")[0]
    return " ".join(w for w in n.replace("recipe", " ").split())


def dedupe(hits: list[tuple[Document, float]]) -> list[tuple[Document, float]]:
    """Drop near-duplicate recipes (e.g. English + 'Recipe In Hindi' copies), keeping the best score."""
    seen, out = set(), []
    for doc, score in sorted(hits, key=lambda h: h[1], reverse=True):
        key = _base_name(doc.metadata.get("name", ""))
        if key not in seen:
            seen.add(key)
            out.append((doc, score))
    return out


def rrf_fuse(dense: list[tuple[Document, float]], sparse: list[tuple[Document, float]],
             k: int = 60) -> list[tuple[Document, float]]:
    """Reciprocal Rank Fusion: merge two ranked lists using RANKS, not raw scores.

    Dense scores (cosine, 0..1) and sparse scores (keyword dot-product, any size)
    are on different scales, so we can't just add them. Instead each list gives
    a recipe 1 / (k + rank) points; recipes high in BOTH lists win.
    Returned scores are rescaled to 0..1 (1.0 = ranked #1 in both lists).
    """
    points: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for results in (dense, sparse):
        for rank, (doc, _) in enumerate(results, start=1):
            points[doc.id] = points.get(doc.id, 0.0) + 1.0 / (k + rank)
            docs.setdefault(doc.id, doc)
    best_possible = 2.0 / (k + 1)
    fused = [(docs[i], p / best_possible) for i, p in points.items()]
    return sorted(fused, key=lambda h: h[1], reverse=True)


def urgency(expiry: date, today: date) -> float:
    """1.0 if it expires today (or already has), fading towards 0 over ~a week."""
    days_left = (expiry - today).days
    if days_left <= 0:
        return 1.0
    return 1.0 / (1 + days_left / 2)


def matches(pantry_item: str, recipe_ingredients: list[str]) -> bool:
    """'tomatoes' matches 'tomato'; 'palak' matches 'spinach leaves palak'."""
    item = pantry_item.lower().strip()
    for suffix in ("oes", "s"):  # tomatoes -> tomato, onions -> onion
        if item.endswith(suffix) and len(item) > 4:
            item = item[: -len(suffix)] + ("o" if suffix == "oes" else "")
            break
    return bool(item) and any(item in ing for ing in recipe_ingredients)


def rerank(hits: list[tuple[Document, float]], pantry: list[dict], today: date | None = None,
           top_n: int = 5, expiry_weight: float = 0.6) -> list[dict]:
    """
    hits:   [(Document, similarity_score)] from PineconeVectorStore
    pantry: [{"name": "palak", "expiry": date(...)}]
    returns [{"doc", "score", "final_score", "uses"}], best first
    """
    today = today or date.today()
    ranked = []
    for doc, score in hits:
        ingredients = doc.metadata.get("ingredients", [])
        used = [p for p in pantry if matches(p["name"], ingredients)]
        expiry_score = sum(urgency(p["expiry"], today) for p in used)
        coverage = len(used) / max(len(pantry), 1)
        final = (1 - expiry_weight) * score + expiry_weight * (expiry_score + coverage) / 2
        ranked.append({"doc": doc, "score": score, "final_score": final,
                       "uses": [p["name"] for p in sorted(used, key=lambda p: p["expiry"])]})
    ranked.sort(key=lambda h: h["final_score"], reverse=True)
    return ranked[:top_n]
