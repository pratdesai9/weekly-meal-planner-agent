"""The agent's two kinds of memory, both in SQLite so they survive restarts.

1. Short-term (one planning run): a LangGraph *checkpointer*. It saves the graph's
   state after every step, keyed by thread_id. That is what lets a run pause for
   human review and resume later, even after the app restarts.
2. Long-term (across runs): a LangGraph *Store* holding the household profile:
   household size, diet, allergies, dislikes, and recipes the user swapped out.
"""
import sqlite3
from functools import lru_cache

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

import config

PROFILE_NS = ("profile", config.USER_ID)

DEFAULT_PREFS = {
    "household_size": 4,
    "diet": "Vegetarian",
    "allergies": [],          # hard limit: never suggest
    "dislikes": [],           # hard limit too, learned from swaps or set by the user
    "favourite_cuisines": [],
    "avoid_recipes": [],      # [{"id", "name"}] swapped out before
}


def _conn(name: str) -> sqlite3.Connection:
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(config.STATE_DIR / name, check_same_thread=False, isolation_level=None)


@lru_cache
def checkpointer() -> SqliteSaver:
    saver = SqliteSaver(_conn("checkpoints.db"))
    saver.setup()
    return saver


@lru_cache
def store() -> SqliteStore:
    s = SqliteStore(_conn("memory.db"))
    s.setup()
    return s


def get_prefs() -> dict:
    item = store().get(PROFILE_NS, "prefs")
    return {**DEFAULT_PREFS, **(item.value if item else {})}


def save_prefs(prefs: dict) -> None:
    store().put(PROFILE_NS, "prefs", {**DEFAULT_PREFS, **prefs})


def merge_learned(prefs: dict, learned: dict) -> dict:
    """Add newly learned dislikes / avoided recipes to the profile (no duplicates)."""
    out = dict(prefs)
    out["dislikes"] = sorted({*prefs.get("dislikes", []), *learned.get("dislikes", [])})
    seen = {r["id"] for r in prefs.get("avoid_recipes", [])}
    out["avoid_recipes"] = prefs.get("avoid_recipes", []) + [
        r for r in learned.get("avoid_recipes", []) if r["id"] not in seen]
    return out
