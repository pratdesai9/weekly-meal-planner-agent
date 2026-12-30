"""The household's pantry and saved meal plans, in SQLite.

Reads are free for the agent to call. Writes happen in exactly two places:
  - replace_pantry(): the user edits the pantry table in the app (their own action)
  - apply_approved_changes(): runs only after the user approves, all-or-nothing
"""
import csv
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

import config
import faults

SCHEMA = """
CREATE TABLE IF NOT EXISTS pantry (
    name       TEXT PRIMARY KEY,
    quantity   REAL,             -- NULL = "have some, amount not tracked"
    unit       TEXT,             -- g, kg, ml, l, pcs, bunch ...
    expiry     TEXT,             -- ISO date, NULL = does not expire soon
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meal_plans (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    thread_id    TEXT,
    request_json TEXT NOT NULL,
    plan_json    TEXT NOT NULL,
    grocery_json TEXT NOT NULL,
    export_path  TEXT
);
"""

# A realistic starting pantry so the demo works on first run.
SEED = [("palak", 1, "bunch", 1), ("paneer", 200, "g", 2), ("tomato", 6, "pcs", 3),
        ("methi", 1, "bunch", 2), ("curd", 400, "g", 4), ("potato", 1, "kg", 20),
        ("onion", 2, "kg", 25), ("toor dal", 500, "g", None), ("rice", 5, "kg", None),
        ("besan", 500, "g", None)]


def db_path() -> Path:
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    return config.STATE_DIR / "pantry.db"


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(db_path(), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def init_db(seed: bool = True) -> None:
    with closing(connect()) as conn, conn:
        empty = conn.execute("SELECT COUNT(*) FROM pantry").fetchone()[0] == 0
        if seed and empty and not conn.execute("SELECT COUNT(*) FROM meal_plans").fetchone()[0]:
            today = date.today()
            conn.executemany(
                "INSERT INTO pantry VALUES (?, ?, ?, ?, ?)",
                [(n, q, u, (today + timedelta(days=d)).isoformat() if d is not None else None,
                  _now()) for n, q, u, d in SEED])


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _row(r: sqlite3.Row) -> dict:
    return {"name": r["name"], "quantity": r["quantity"], "unit": r["unit"],
            "expiry": date.fromisoformat(r["expiry"]) if r["expiry"] else None}


# ── Reads ──────────────────────────────────────────────────────────────────
def get_pantry() -> list[dict]:
    with closing(connect()) as conn:
        rows = conn.execute("SELECT * FROM pantry ORDER BY expiry IS NULL, expiry, name").fetchall()
    return [_row(r) for r in rows]


def get_expiring(pantry: list[dict], days: int = config.EXPIRING_SOON_DAYS) -> list[dict]:
    """Items that expire within `days` days (or already have), soonest first."""
    cutoff = date.today() + timedelta(days=days)
    return [p for p in pantry if p["expiry"] and p["expiry"] <= cutoff]


def list_plans(limit: int = 20) -> list[dict]:
    with closing(connect()) as conn:
        rows = conn.execute("SELECT * FROM meal_plans ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"id": r["id"], "created_at": r["created_at"], "request": json.loads(r["request_json"]),
             "plan": json.loads(r["plan_json"]), "grocery": json.loads(r["grocery_json"]),
             "export_path": r["export_path"]} for r in rows]


# ── Writes ─────────────────────────────────────────────────────────────────
def replace_pantry(items: list[dict]) -> None:
    """The user saved the pantry table in the app."""
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM pantry")
        conn.executemany("INSERT OR REPLACE INTO pantry VALUES (?, ?, ?, ?, ?)", [
            (i["name"].strip().lower(), i.get("quantity"), i.get("unit") or None,
             i["expiry"].isoformat() if i.get("expiry") else None, _now())
            for i in items if i.get("name", "").strip()])


def apply_approved_changes(*, thread_id: str, request: dict, plan: list[dict],
                           grocery: list[dict], pantry_updates: list[dict]) -> str:
    """Save the plan, update the pantry and export the grocery list, all or nothing.

    The CSV is written to a temp file first and only renamed into place after the
    database commit, so a failure at any step leaves no half-done changes.
    Returns the path of the exported CSV.
    """
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    final = config.EXPORT_DIR / f"grocery-{stamp}.csv"
    tmp = final.with_suffix(".csv.tmp")
    conn = connect()
    try:
        with conn:  # one transaction: commit on success, roll back on any exception
            conn.execute(
                "INSERT INTO meal_plans (created_at, thread_id, request_json, plan_json, grocery_json,"
                " export_path) VALUES (?, ?, ?, ?, ?, ?)",
                (_now(), thread_id, json.dumps(request, default=str), json.dumps(plan, default=str),
                 json.dumps(grocery, default=str), str(final)))
            for u in pantry_updates:
                if u["new_quantity"] is None or u["new_quantity"] <= 0:
                    conn.execute("DELETE FROM pantry WHERE name = ?", (u["name"],))
                else:
                    conn.execute("UPDATE pantry SET quantity = ?, updated_at = ? WHERE name = ?",
                                 (u["new_quantity"], _now(), u["name"]))
            _write_csv(tmp, grocery)
        tmp.replace(final)
        return str(final)
    finally:
        conn.close()
        tmp.unlink(missing_ok=True)


def _write_csv(path: Path, grocery: list[dict]) -> None:
    if faults.on("export"):
        raise faults.InjectedFault("simulated export failure (disk full)")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["aisle", "item", "quantity", "status", "for_recipes"])
        w.writeheader()
        for g in grocery:
            w.writerow({k: (", ".join(g[k]) if isinstance(g.get(k), list) else g.get(k, ""))
                        for k in w.fieldnames})
