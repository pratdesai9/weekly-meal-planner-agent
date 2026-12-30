"""The tools the planner agent may call. All of them only READ.

Write actions (save the plan, change the pantry, export the list) are deliberately
NOT tools: the model cannot call them at all. The graph runs them itself, and only
after the user approves (see graph.py: approve_changes -> execute).

Tools are built per run by make_tools(ctx) so they can see this run's request,
pantry and preferences. The household's hard limits (diet, allergies, dislikes)
are applied inside search_recipes, so the model cannot forget or override them.
"""
import json
from datetime import date

from langchain_core.tools import tool

import config
from recipe_search import search as rs


def _emit(event: str) -> None:
    """Send a progress line to the app while the agent works (LangGraph custom stream)."""
    try:
        from langgraph.config import get_stream_writer
        get_stream_writer()({"event": event})
    except Exception:
        pass  # not running inside a streaming graph (e.g. a unit test)


def make_tools(ctx: dict) -> list:
    """ctx: {"request", "pantry", "prefs", "notes": list[str], "seen": dict[id, recipe]}"""
    req, prefs, pantry = ctx["request"], ctx["prefs"], ctx["pantry"]
    hard_excludes = [*prefs.get("allergies", []), *prefs.get("dislikes", [])]
    avoid_ids = {r["id"] for r in prefs.get("avoid_recipes", [])}

    @tool
    def search_recipes(query: str, cuisine: str | None = None, max_time: int | None = None) -> str:
        """Search the recipe collection (~6,700 Indian recipes).

        Args:
            query: what to look for, e.g. "palak paneer curry" or "quick dal with tomato".
                Mention pantry ingredients you want to use up.
            cuisine: optional cuisine, e.g. "Maharashtrian", "South Indian", "Gujarati".
                Leave empty to use the household's requested cuisines.
            max_time: optional max total minutes. Leave empty to use the requested limit.

        The household's diet, allergies and dislikes are always applied automatically.
        Results are ranked so recipes using soon-to-expire pantry items come first.
        """
        cuisines = [cuisine] if cuisine else req.get("cuisines")
        _emit(f"🔎 Searching: “{query}”" + (f" ({cuisine})" if cuisine else ""))
        results, notes = rs.search_recipes(
            query, pantry=pantry, diet=req.get("diet"), cuisines=cuisines,
            max_time=max_time or req.get("max_time"), meal=req.get("meal", "Dinner"),
            exclude_terms=hard_excludes, exclude_ids=avoid_ids)
        for n in notes:
            if n not in ctx["notes"]:
                ctx["notes"].append(n)
                _emit(f"⚠️ {n}")
        for r in results:
            ctx["seen"][r["id"]] = r
        return json.dumps({"results": results, "notes": notes})

    @tool
    def get_recipe_details(recipe_id: str) -> str:
        """Get the full ingredients and servings of one recipe by its id (e.g. "recipe-149")."""
        r = rs.get_recipe(recipe_id)
        if not r:
            return json.dumps({"error": f"No recipe with id {recipe_id}. Use an id from search results."})
        _emit(f"📖 Reading recipe: {r['name']}")
        return json.dumps({k: r[k] for k in ("id", "name", "cuisine", "course", "diet",
                                             "total_time", "servings", "ingredients")})

    @tool
    def get_pantry() -> str:
        """List what is in the pantry, with days until each item expires (soonest first)."""
        today = date.today()
        return json.dumps([{"name": p["name"], "quantity": p["quantity"], "unit": p["unit"],
                            "expires_in_days": (p["expiry"] - today).days if p["expiry"] else None}
                           for p in pantry])

    @tool
    def get_expiring_items(within_days: int = config.EXPIRING_SOON_DAYS) -> str:
        """List pantry items that expire within `within_days` days. Plan these first."""
        today = date.today()
        return json.dumps([{"name": p["name"], "expires_in_days": (p["expiry"] - today).days}
                           for p in pantry if p["expiry"] and (p["expiry"] - today).days <= within_days])

    @tool
    def get_preferences() -> str:
        """The household's saved profile: size, diet, allergies, dislikes, favourite cuisines."""
        return json.dumps({k: prefs.get(k) for k in ("household_size", "diet", "allergies",
                                                     "dislikes", "favourite_cuisines")})

    return [search_recipes, get_recipe_details, get_pantry, get_expiring_items, get_preferences]
