"""One search function for the agent: Week 2 hybrid search + expiry re-ranking,
with retries, a local fallback and automatic filter relaxation.

    results, notes = search_recipes("paneer curry", pantry=[...], diet="Vegetarian")

`notes` tells the caller (and the user) what went wrong or what had to be relaxed,
e.g. "Pinecone unavailable, used local keyword search".
"""
import re
import time
from datetime import date
from functools import lru_cache

from langchain_core.documents import Document

import config
import faults
import rules
from recipe_search.recipes import load_recipes, to_document
from recipe_search.rerank import dedupe, rerank, rrf_fuse

PINECONE_ATTEMPTS = 2
_STOP = {"a", "an", "the", "with", "and", "or", "for", "of", "in", "something", "recipe",
         "dish", "quick", "easy", "i", "have", "ingredients", "some", "using", "use", "make"}


# ── Catalog: the full recipe list from the CSV, by id ───────────────────────
@lru_cache
def catalog() -> dict[str, dict]:
    """All recipes by id. Used for details, the checker, and as the offline fallback."""
    if not config.DATA_FILE.exists():
        return {}
    return {r["id"]: r for r in load_recipes(str(config.DATA_FILE))}


def get_recipe(recipe_id: str) -> dict | None:
    return catalog().get(recipe_id)


def _as_recipe(doc: Document) -> dict:
    """Pinecone result -> recipe dict (catalog copy if we have it, else the metadata)."""
    return catalog().get(doc.id) or {"id": doc.id, **doc.metadata}


# ── Pinecone (dense + sparse), with retries ────────────────────────────────
@lru_cache
def _stores():
    from recipe_search.vectorstore import get_sparse_store, get_vectorstore
    return get_vectorstore(), (get_sparse_store() if config.HYBRID else None)


def _pinecone(query: str, flt: dict | None) -> list[tuple[Document, float]]:
    last_err = None
    for attempt in range(PINECONE_ATTEMPTS):
        try:
            if faults.on("pinecone"):
                raise faults.InjectedFault("simulated Pinecone outage")
            dense_store, sparse_store = _stores()
            dense = dense_store.similarity_search_with_score(query, k=config.TOP_K, filter=flt)
            if sparse_store is None:
                return dense
            sparse = sparse_store.similarity_search_with_score(query, k=config.TOP_K, filter=flt)
            return rrf_fuse(dense, sparse, k=config.RRF_K)
        except Exception as e:  # network error, rate limit, outage...
            last_err = e
            time.sleep(0.5 * (2 ** attempt))  # 0.5s, 1s
    raise RuntimeError(f"Pinecone failed after {PINECONE_ATTEMPTS} tries: {last_err}")


# ── Local fallback: simple keyword scoring over the CSV ─────────────────────
def _local(query: str, cuisines: list[str] | None, courses: list[str] | None,
           max_time: int | None) -> list[tuple[Document, float]]:
    words = [w for w in re.findall(r"[a-z]+", query.lower()) if w not in _STOP and len(w) > 2]
    hits = []
    for r in catalog().values():
        if cuisines and r["cuisine"] not in cuisines:
            continue
        if courses and r["course"] not in courses:
            continue
        if max_time and not (0 < r["total_time"] <= max_time):
            continue
        hay = f"{r['name']} {' '.join(r['ingredients'])}".lower()
        score = sum(w in hay for w in words) / max(len(words), 1)
        if score > 0:
            hits.append((to_document(r), score))
    hits.sort(key=lambda h: h[1], reverse=True)
    return hits[: config.TOP_K * 3]


# ── The search the agent calls ─────────────────────────────────────────────
def _expand(cuisines: list[str] | None) -> list[str] | None:
    if not cuisines:
        return None
    return sorted({lbl for c in cuisines for lbl in config.CUISINE_GROUPS.get(c, [c])})


def search_recipes(query: str, *, pantry: list[dict] | None = None, diet: str | None = None,
                   cuisines: list[str] | None = None, max_time: int | None = None,
                   meal: str | None = "Dinner", exclude_terms: list[str] | None = None,
                   exclude_ids: set[str] | None = None, top_n: int | None = None,
                   ) -> tuple[list[dict], list[str]]:
    """Returns (recipes best-first, notes). Diet and exclusions are never relaxed."""
    pantry = [p for p in (pantry or []) if p.get("expiry")]
    exclude_terms, exclude_ids = exclude_terms or [], exclude_ids or set()
    courses = config.MEAL_COURSES.get(meal or "", None)
    labels = _expand(cuisines)
    top_n = top_n or config.SEARCH_RESULTS

    # Try the full request first, then loosen soft filters one at a time.
    attempts = [("", labels, max_time)]
    if max_time:
        attempts.append((f"no recipes under {max_time} min, so the time limit was relaxed", labels, None))
    if labels:
        attempts.append(("no matches in that cuisine, so the cuisine filter was relaxed", None, None))

    notes: list[str] = []
    for relax_note, cuisine_labels, time_limit in attempts:
        flt = {}
        if cuisine_labels:
            flt["cuisine"] = {"$in": cuisine_labels}
        if courses:
            flt["course"] = {"$in": courses}
        if time_limit:
            flt["total_time"] = {"$lte": time_limit}
        try:
            hits = _pinecone(query, flt or None)
        except Exception as e:
            if "local keyword search" not in " ".join(notes):
                notes.append(f"Recipe database (Pinecone) unavailable, used local keyword search ({e})"[:200])
            hits = _local(query, cuisine_labels, courses, time_limit)

        kept = []
        for doc, score in dedupe(hits):
            r = _as_recipe(doc)
            if r["id"] in exclude_ids or not rules.diet_ok(r, diet) or rules.excluded_by(r, exclude_terms):
                continue
            kept.append((to_document(r) if r.get("ingredients") else doc, score))
        if kept:
            if relax_note:
                notes.append(relax_note.capitalize())
            ranked = rerank(kept, pantry, today=date.today(), top_n=top_n)
            return [{**_summary(_as_recipe(h["doc"])), "uses_expiring": h["uses"],
                     "score": round(h["final_score"], 3)} for h in ranked], notes
    notes.append("No recipes matched even after relaxing the time and cuisine filters")
    return [], notes


def _summary(r: dict) -> dict:
    return {"id": r["id"], "name": r["name"], "cuisine": r["cuisine"], "course": r["course"],
            "diet": r["diet"], "total_time": r["total_time"]}
