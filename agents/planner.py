"""Planner agent: a ReAct tool-calling agent that picks one recipe per day.

The model decides which searches to run and which recipes to pick. Middleware
handles reliability:
  - ModelFallbackMiddleware: main model fails -> next model in the list
  - ModelCallLimitMiddleware / ToolCallLimitMiddleware: hard caps, so a confused
    model cannot loop forever or burn the budget
  - ToolStrategy(MealPlan): the final answer must match the MealPlan schema;
    if it does not, the error is sent back to the model to fix
If the agent still fails, plan_fallback() builds a plan from the best search
results in plain Python, so the user always gets something to review.
"""
from datetime import date

from langchain.agents import create_agent
from langchain.agents.middleware import (ModelCallLimitMiddleware, ModelFallbackMiddleware,
                                         ToolCallLimitMiddleware)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import config
import llm
from recipe_search import search as rs
from recipe_search.rerank import _base_name, matches
from tools import _emit, make_tools


class DayPick(BaseModel):
    day: str = Field(description="Day name exactly as requested, e.g. 'Monday'")
    recipe_id: str = Field(description="Recipe id from search_recipes results, e.g. 'recipe-149'")
    reason: str = Field(description="One short sentence: why this recipe, which expiring items it uses")


class MealPlan(BaseModel):
    days: list[DayPick] = Field(description="One pick per requested day, in day order")
    summary: str = Field(description="One or two sentences about the plan as a whole")


SYSTEM = """You are a meal planner for an Indian household. Plan exactly one {meal} recipe for each day you are asked to plan.

How to work:
1. Call get_expiring_items first. Those items must be used up, on the EARLIEST days.
2. Use search_recipes to find candidates: one targeted search per expiring item, plus a few searches for variety (dal, sabzi, rice dish, curry...). Keep it efficient: about 4 to 8 searches in total.
3. Pick a varied plan: never repeat a dish, mix dish types and main ingredients, avoid the same cuisine three days in a row, and respect the time limit. Each pick must be a proper main dish for the meal (curry, dal, sabzi, rice dish, khichdi, paratha...), not a porridge, snack, chutney, raita or drink.
4. Return the plan in the MealPlan format, with a one-sentence reason per day naming the expiring items it uses.

Rules:
- Only use recipe ids that appeared in search_recipes results. Never invent recipes or ids.
- Diet, allergies and dislikes are already filtered by the search tool; do not try to work around them.
- If search notes say a filter was relaxed, mention it in that day's reason."""


def _request_text(state: dict) -> str:
    req, prefs = state["request"], state["prefs"]
    lines = [
        f"Days to plan: {', '.join(state['days_to_plan'])}",
        f"Meal: {req.get('meal', 'Dinner')} for {req.get('servings')} people",
        f"Diet: {req.get('diet') or 'Any'}",
        f"Cuisines: {', '.join(req.get('cuisines') or []) or 'any'}"
        + (f" (household favourites: {', '.join(prefs['favourite_cuisines'])})"
           if prefs.get("favourite_cuisines") else ""),
        f"Max total time per recipe: {req.get('max_time') or 'no limit'} minutes",
    ]
    if req.get("notes"):
        lines.append(f"User's notes: {req['notes']}")
    locked = [p for p in state.get("plan", []) if p["day"] not in state["days_to_plan"]]
    if locked:
        lines.append("Already decided (keep these, do not repeat them): " +
                     "; ".join(f"{p['day']}: {p['name']} ({p['cuisine']})" for p in locked))
    if state.get("issues"):
        lines.append("Problems the checker found in your last plan. Fix them:\n" +
                     "\n".join(f"- {i['day'] or 'plan'}: {i['message']}" for i in state["issues"]))
    if state.get("feedback"):
        lines.append(f"The user asked for changes:\n{state['feedback']}")
    return "\n".join(lines)


def build_agent(ctx: dict):
    models = llm.planner_models()
    middleware = [
        ModelCallLimitMiddleware(run_limit=config.PLANNER_MAX_MODEL_CALLS, exit_behavior="end"),
        ToolCallLimitMiddleware(run_limit=config.PLANNER_MAX_TOOL_CALLS, exit_behavior="continue"),
    ]
    if len(models) > 1:
        middleware.insert(0, ModelFallbackMiddleware(*models[1:]))
    return create_agent(
        model=models[0], tools=make_tools(ctx), middleware=middleware,
        system_prompt=SYSTEM.format(meal=ctx["request"].get("meal", "Dinner").lower()),
        response_format=ToolStrategy(MealPlan), name="planner")


def enrich(day: str, recipe_id: str, reason: str, pantry: list[dict]) -> dict:
    """A day's pick + the recipe facts the checker, shopper and app need."""
    r = rs.get_recipe(recipe_id) or {}
    today = date.today()
    used = [p for p in pantry if r and matches(p["name"], r.get("ingredients", []))]
    soon = [p["name"] for p in used if p["expiry"]
            and (p["expiry"] - today).days <= config.EXPIRING_SOON_DAYS]
    return {"day": day, "recipe_id": recipe_id, "name": r.get("name", "UNKNOWN RECIPE"),
            "cuisine": r.get("cuisine", ""), "course": r.get("course", ""), "diet": r.get("diet", ""),
            "total_time": r.get("total_time", 0), "servings": r.get("servings") or 4,
            "url": r.get("url", ""), "uses": [p["name"] for p in used], "uses_expiring": soon,
            "reason": reason}


def plan_fallback(state: dict, ctx: dict) -> list[dict]:
    """No usable answer from the model: take the best distinct search results, in order."""
    candidates = sorted(ctx["seen"].values(), key=lambda r: r.get("score", 0), reverse=True)
    if not candidates:
        query = " ".join(p["name"] for p in state["pantry"][:5]) or "dal sabzi"
        candidates, notes = rs.search_recipes(
            query, pantry=state["pantry"], diet=state["request"].get("diet"),
            cuisines=state["request"].get("cuisines"), max_time=state["request"].get("max_time"),
            meal=state["request"].get("meal"), top_n=10,
            exclude_terms=[*state["prefs"]["allergies"], *state["prefs"]["dislikes"]])
        ctx["notes"].extend(notes)
    taken = {_base_name(p["name"]) for p in state.get("plan", []) if p["day"] not in state["days_to_plan"]}
    picks = []
    for day in state["days_to_plan"]:
        r = next((c for c in candidates if _base_name(c["name"]) not in taken), None)
        if r:
            taken.add(_base_name(r["name"]))
            picks.append(enrich(day, r["id"], "Picked automatically from the top search results "
                                "(the AI planner was unavailable).", state["pantry"]))
    return picks


def run_planner(state: dict) -> dict:
    """Plan state['days_to_plan']; returns {"picks": [...], "notes": [...], "summary": str}."""
    ctx = {"request": state["request"], "pantry": state["pantry"], "prefs": state["prefs"],
           "notes": [], "seen": {}}
    _emit(f"🧠 Planner is working on: {', '.join(state['days_to_plan'])}")
    summary, picks = "", []
    try:
        out = build_agent(ctx).invoke({"messages": [HumanMessage(_request_text(state))]},
                                      {"recursion_limit": 4 * config.PLANNER_MAX_MODEL_CALLS})
        used = {m.response_metadata.get("model_name", "") for m in out["messages"]
                if getattr(m, "type", "") == "ai"} - {""}
        if used and not any(u.startswith(config.PLANNER_MODEL) for u in used):
            msg = f"Main planner model unavailable; backup model answered ({', '.join(sorted(used))})"
            ctx["notes"].append(msg)
            _emit(f"⚠️ {msg}")
        plan: MealPlan | None = out.get("structured_response")
        if plan is None:
            raise RuntimeError("the planner stopped before giving a final plan (call limit reached)")
        wanted = set(state["days_to_plan"])
        picks = [enrich(d.day, d.recipe_id, d.reason, state["pantry"]) for d in plan.days if d.day in wanted]
        summary = plan.summary
    except Exception as e:
        msg = f"AI planner failed ({type(e).__name__}: {str(e)[:150]}); used top search results instead"
        ctx["notes"].append(msg)
        _emit(f"⚠️ {msg}")
        picks = plan_fallback(state, ctx)
    return {"picks": picks, "notes": ctx["notes"], "summary": summary}
