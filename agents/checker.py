"""Plan checker: plain-Python rules, no LLM.

Returns a list of issues. "hard" issues break a limit the household set (diet,
allergy, unknown recipe, missing day, repeated dish) and always send the plan
back to the planner. "soft" issues are quality problems (time limit, variety,
unused expiring items) and get one retry.
"""
import config
import rules
from pantry_db import get_expiring
from recipe_search import search as rs
from recipe_search.rerank import _base_name


def _issue(severity: str, day: str | None, message: str) -> dict:
    return {"severity": severity, "day": day, "message": message}


def check_plan(plan: list[dict], request: dict, prefs: dict, pantry: list[dict]) -> list[dict]:
    issues = []
    by_day = {p["day"]: p for p in plan}
    excludes = [*prefs.get("allergies", []), *prefs.get("dislikes", [])]
    avoid = {r["id"] for r in prefs.get("avoid_recipes", [])}
    meal_courses = config.MEAL_COURSES.get(request.get("meal", "Dinner"), [])

    for day in request["days"]:
        if day not in by_day:
            issues.append(_issue("hard", day, "No recipe planned for this day."))

    seen_names = {}
    for p in plan:
        r = rs.get_recipe(p["recipe_id"])
        if not r:
            issues.append(_issue("hard", p["day"], f"Recipe id {p['recipe_id']} does not exist. "
                                 "Pick a recipe from search results."))
            continue
        if not rules.diet_ok(r, request.get("diet")):
            issues.append(_issue("hard", p["day"], f"{r['name']} is not {request['diet']}."))
        if hit := rules.excluded_by(r, excludes):
            issues.append(_issue("hard", p["day"], f"{r['name']} contains {', '.join(hit)}, "
                                 "which the household avoids."))
        if r["id"] in avoid:
            issues.append(_issue("hard", p["day"], f"{r['name']} was swapped out before; pick another."))
        base = _base_name(r["name"])
        if base in seen_names:
            issues.append(_issue("hard", p["day"], f"{r['name']} repeats {seen_names[base]}'s dish."))
        seen_names.setdefault(base, p["day"])
        if request.get("max_time") and r["total_time"] > request["max_time"]:
            issues.append(_issue("soft", p["day"], f"{r['name']} takes {r['total_time']} min, "
                                 f"over the {request['max_time']} min limit."))
        if meal_courses and r["course"] not in meal_courses:
            issues.append(_issue("soft", p["day"], f"{r['name']} is a {r['course']}, "
                                 f"not a full {request.get('meal', 'dinner').lower()}."))

    ordered = [by_day[d] for d in request["days"] if d in by_day]
    for i in range(2, len(ordered)):
        trio = ordered[i - 2: i + 1]
        if trio[0]["cuisine"] and len({p["cuisine"] for p in trio}) == 1:
            issues.append(_issue("soft", trio[2]["day"], f"{trio[0]['cuisine']} three days in a row "
                                 f"({trio[0]['day']}–{trio[2]['day']}); vary the cuisine."))

    used = {u for p in plan for u in p.get("uses", [])}
    unused = [e["name"] for e in get_expiring(pantry) if e["name"] not in used]
    if unused:
        issues.append(_issue("soft", None, f"These pantry items expire soon but are not used: "
                             f"{', '.join(unused)}."))
    return issues


def needs_retry(issues: list[dict], attempts: int) -> bool:
    """Hard issues: up to MAX_CHECK_RETRIES retries. Soft only: one retry."""
    if any(i["severity"] == "hard" for i in issues):
        return attempts <= config.MAX_CHECK_RETRIES
    return bool(issues) and attempts <= 1
