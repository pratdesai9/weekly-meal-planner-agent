"""Shopper: turns the approved plan into a grocery list and pantry updates.

Split of work:
  - LLM (cheap model): read messy ingredient lines (some are in Hindi) and return
    clean rows: item, quantity, unit, aisle, is_staple. That is a language task.
  - Python: scale to the household size, add up the same items across recipes,
    subtract what is in the pantry. That is arithmetic, so no LLM.
If the LLM fails, a plain-Python parser gives a list without quantities.
"""
from collections import defaultdict
from datetime import date
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

import config
import llm
from recipe_search import search as rs
from recipe_search.rerank import matches
from tools import _emit

Aisle = Literal["Vegetables & Fruits", "Dairy", "Grains & Flours", "Lentils & Beans",
                "Spices & Masalas", "Oils & Condiments", "Nuts & Dry Fruits", "Meat & Seafood",
                "Bakery", "Other"]


class Ingredient(BaseModel):
    recipe_id: str
    item: str = Field(description="Common English name, lowercase, singular, e.g. 'tomato', "
                                  "'paneer', 'toor dal', 'spinach (palak)'")
    quantity: float | None = Field(description="Amount for the recipe as written; null if 'to taste'")
    unit: str | None = Field(description="One of: g, ml, pcs, tsp, tbsp, cup, bunch, inch, pinch; "
                                         "null if counted without a unit")
    aisle: Aisle
    is_staple: bool = Field(description="True for salt, water, cooking oil, sugar and common "
                                        "whole/ground spices most Indian kitchens always have")


class IngredientList(BaseModel):
    items: list[Ingredient]


PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You convert recipe ingredient lists into clean shopping rows. Rules:\n"
     "- One row per ingredient per recipe. Translate Hindi into English (keep the Indian name "
     "in brackets if common, e.g. 'fenugreek leaves (methi)').\n"
     "- Convert kg to g and litres to ml. Fractions to decimals (1/2 -> 0.5).\n"
     "- Skip water. Do not invent ingredients that are not listed."),
    ("human", "{recipes}"),
])

_UNIT_ALIASES = {"kg": ("g", 1000), "l": ("ml", 1000), "litre": ("ml", 1000), "gm": ("g", 1),
                 "grams": ("g", 1), "piece": ("pcs", 1), "pieces": ("pcs", 1), None: ("pcs", 1)}


def _norm_unit(unit: str | None, qty: float | None) -> tuple[str, float | None]:
    u = (unit or "").lower().strip() or None
    base, factor = _UNIT_ALIASES.get(u, (u, 1))
    return base, (qty * factor if qty is not None else None)


def _parse_with_llm(recipes: list[dict]) -> list[Ingredient]:
    text = "\n\n".join(f"recipe_id: {r['id']}\nname: {r['name']}\ningredients: {r['ingredients_text']}"
                       for r in recipes)
    chain = PROMPT | llm.structured_shopper(IngredientList)
    return chain.invoke({"recipes": text}).items


def _parse_plain(recipes: list[dict]) -> list[Ingredient]:
    """Fallback: names only, from the Week 2 cleaner. No quantities, no aisles."""
    out = []
    for r in recipes:
        for name in r["ingredients"]:
            if name and name != "water":
                out.append(Ingredient(recipe_id=r["id"], item=name, quantity=None, unit=None,
                                      aisle="Other", is_staple=name in ("salt", "oil", "sugar")))
    return out


def _in_pantry(item: str, pantry: list[dict]) -> dict | None:
    item_l = item.lower()
    for p in pantry:
        if matches(p["name"], [item_l]) or matches(item_l.split(" (")[0], [p["name"]]):
            return p
    return None


def build_grocery(plan: list[dict], servings: int, pantry: list[dict]) -> dict:
    """Returns {"grocery": [...], "pantry_updates": [...], "notes": [...]}"""
    notes: list[str] = []
    recipes = [r for r in (rs.get_recipe(p["recipe_id"]) for p in plan) if r]
    names = {r["id"]: r["name"] for r in recipes}
    scale = {r["id"]: servings / (r["servings"] or 4) for r in recipes}

    _emit("🛒 Shopper is reading the ingredient lists")
    try:
        rows = _parse_with_llm(recipes)
        if not rows:
            raise ValueError("empty ingredient list")
    except Exception as e:
        notes.append(f"Ingredient parser AI failed ({type(e).__name__}); list has names only, "
                     "no quantities or aisles")
        _emit(f"⚠️ {notes[-1]}")
        rows = _parse_plain(recipes)

    # Add up the same item (same unit) across recipes, scaled to the household size.
    merged: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row.recipe_id not in names:
            continue
        unit, qty = _norm_unit(row.unit, row.quantity)
        key = (row.item.lower().strip(), unit)
        m = merged.setdefault(key, {"item": key[0], "unit": unit, "quantity": 0.0, "known_qty": True,
                                    "aisle": row.aisle, "staple": row.is_staple, "for_recipes": []})
        if qty is None:
            m["known_qty"] = False
        else:
            m["quantity"] += qty * scale[row.recipe_id]
        if names[row.recipe_id] not in m["for_recipes"]:
            m["for_recipes"].append(names[row.recipe_id])

    # Subtract the pantry.
    rows_out, need_by_pantry = [], defaultdict(list)
    for m in merged.values():
        qty = round(m["quantity"], 1) if m["known_qty"] and m["quantity"] else None
        p = _in_pantry(m["item"], pantry)
        if p:
            need_by_pantry[p["name"]].append((qty, m["unit"]))
        if m["staple"]:
            status = "staple: check"
        elif not p:
            status = "buy"
        elif p["quantity"] is not None and qty is not None and _same_unit(p["unit"], m["unit"]) \
                and _to_base(p) < qty:
            status = "buy"
            qty = round(qty - _to_base(p), 1)
        else:
            status = "have"
        rows_out.append({"aisle": m["aisle"], "item": m["item"], "quantity": qty, "unit": m["unit"],
                         "status": status, "for_recipes": m["for_recipes"]})
    grocery = _one_row_per_item(rows_out)
    grocery.sort(key=lambda g: ({"buy": 0, "have": 1}.get(g["status"], 2), g["aisle"], g["item"]))
    return {"grocery": grocery, "pantry_updates": _pantry_updates(pantry, need_by_pantry),
            "notes": notes}


def _one_row_per_item(rows: list[dict]) -> list[dict]:
    """'garlic 4 pcs' + 'garlic 1 tbsp' -> one row 'garlic: 4 pcs + 1 tbsp'."""
    by_item: dict[str, dict] = {}
    rank = {"buy": 0, "have": 1, "staple: check": 2}
    for r in rows:
        amount = f"{r['quantity']:g} {r['unit']}" if r["quantity"] else ""
        g = by_item.setdefault(r["item"], {"aisle": r["aisle"], "item": r["item"], "amounts": [],
                                           "status": r["status"], "for_recipes": []})
        if amount and r["status"] != "have":
            g["amounts"].append(amount)
        if rank.get(r["status"], 3) < rank.get(g["status"], 3):
            g["status"] = r["status"]
        g["for_recipes"] += [n for n in r["for_recipes"] if n not in g["for_recipes"]]
    return [{"aisle": g["aisle"], "item": g["item"], "quantity": " + ".join(g["amounts"]) or "",
             "status": g["status"], "for_recipes": g["for_recipes"]} for g in by_item.values()]


def _same_unit(pantry_unit: str | None, unit: str) -> bool:
    return _norm_unit(pantry_unit, 1)[0] == unit


def _to_base(p: dict) -> float:
    return _norm_unit(p["unit"], p["quantity"])[1] or 0.0


def _pantry_updates(pantry: list[dict], need: dict[str, list]) -> list[dict]:
    """How each pantry item the plan uses will change.

    Same unit -> subtract. Different/unknown units -> if it expires soon, the plan is
    meant to use it up, so mark it used up; otherwise leave it as is.
    """
    today, updates = date.today(), []
    for p in pantry:
        if p["name"] not in need:
            continue
        expiring = p["expiry"] and (p["expiry"] - today).days <= config.EXPIRING_SOON_DAYS
        total = sum(q for q, u in need[p["name"]] if q is not None and _same_unit(p["unit"], u))
        comparable = any(q is not None and _same_unit(p["unit"], u) for q, u in need[p["name"]])
        if p["quantity"] is not None and comparable:
            new_q = round(_to_base(p) - total, 1)
            factor = _norm_unit(p["unit"], 1)[1] or 1
            new_q = round(new_q / factor, 2) if new_q > 0 else 0
            updates.append({"name": p["name"], "old": f"{p['quantity']:g} {p['unit'] or ''}".strip(),
                            "new_quantity": new_q,
                            "change": "used up" if new_q <= 0 else f"{new_q:g} {p['unit'] or ''} left"})
        elif expiring:
            updates.append({"name": p["name"],
                            "old": f"{p['quantity']:g} {p['unit'] or ''}".strip() if p["quantity"] else "some",
                            "new_quantity": 0, "change": "used up (expiring item)"})
    return updates
