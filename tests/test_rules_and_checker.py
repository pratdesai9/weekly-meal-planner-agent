"""Fast tests, no API calls:  pytest -q"""
from datetime import date, timedelta

import pytest

import rules
from agents import checker
from recipe_search import search as rs

pytestmark = pytest.mark.skipif(not rs.catalog(), reason="needs data/IndianFoodDatasetCSV.csv")


def find(name_part: str) -> dict:
    return next(r for r in rs.catalog().values() if name_part.lower() in r["name"].lower())


# ── Diet and exclusion rules ────────────────────────────────────────────────
def test_egg_curry_in_hindi_is_not_vegetarian():
    egg_curry = find("Dimer Malai Curry")  # ingredients only in Hindi, label "Eggetarian"
    assert not rules.diet_ok(egg_curry, "Vegetarian")
    assert rules.diet_ok(egg_curry, "Eggetarian")


def test_eggless_cake_is_vegetarian():
    cake = {"name": "Eggless Chocolate Cake", "diet": "Vegetarian", "ingredients_text": "flour, cocoa"}
    assert rules.diet_ok(cake, "Vegetarian")


def test_chicken_is_never_vegetarian_even_if_label_says_so():
    r = {"name": "Diabetic friendly curry", "diet": "Diabetic Friendly", "ingredients_text": "chicken, onion"}
    assert not rules.diet_ok(r, "Vegetarian") and not rules.diet_ok(r, "Eggetarian")


def test_sattvic_excludes_onion_and_garlic():
    r = {"name": "Dal", "diet": "Vegetarian", "ingredients_text": "toor dal, onion, salt"}
    assert not rules.diet_ok(r, "No Onion No Garlic (Sattvic)")


def test_exclusions_match_singular_and_plural():
    r = {"name": "Chikki", "ingredients_text": "1 cup Peanut, jaggery"}
    assert rules.excluded_by(r, ["peanuts"]) == ["peanuts"]
    assert rules.excluded_by(r, ["karela"]) == []


# ── Plan checker ─────────────────────────────────────────────────────────────
def pick(day: str, r: dict, uses=()) -> dict:
    return {"day": day, "recipe_id": r["id"], "name": r["name"], "cuisine": r["cuisine"],
            "course": r["course"], "uses": list(uses)}


REQ = {"days": ["Monday", "Tuesday", "Wednesday"], "diet": "Vegetarian", "max_time": 60, "meal": "Dinner"}
PREFS = {"allergies": [], "dislikes": ["karela"], "avoid_recipes": []}


def test_checker_flags_missing_day_unknown_recipe_and_repeat():
    dal = find("Dhaba Style Dal Palak")
    plan = [pick("Monday", dal), pick("Tuesday", dal),
            {"day": "Wednesday", "recipe_id": "recipe-does-not-exist", "name": "?", "cuisine": "",
             "course": "", "uses": []}]
    msgs = [i["message"] for i in checker.check_plan(plan[:3], REQ, PREFS, []) if i["severity"] == "hard"]
    assert any("repeats" in m for m in msgs)
    assert any("does not exist" in m for m in msgs)
    issues = checker.check_plan(plan[:1], REQ, PREFS, [])
    assert {i["day"] for i in issues if "No recipe" in i["message"]} == {"Tuesday", "Wednesday"}


def test_checker_flags_diet_and_dislike():
    egg_curry = find("Dimer Malai Curry")
    karela = next(r for r in rs.catalog().values()
                  if "karela" in r["ingredients_text"].lower() and rules.diet_ok(r, "Vegetarian"))
    issues = checker.check_plan([pick("Monday", egg_curry), pick("Tuesday", karela)], REQ, PREFS, [])
    hard = [i for i in issues if i["severity"] == "hard"]
    assert any(i["day"] == "Monday" and "not Vegetarian" in i["message"] for i in hard)
    assert any(i["day"] == "Tuesday" and "karela" in i["message"] for i in hard)


def test_checker_flags_unused_expiring_items_as_soft():
    dal = find("Dhaba Style Dal Palak")
    pantry = [{"name": "methi", "quantity": 1, "unit": "bunch", "expiry": date.today() + timedelta(1)}]
    issues = checker.check_plan([pick("Monday", dal)], {**REQ, "days": ["Monday"]}, PREFS, pantry)
    assert [i["severity"] for i in issues if "methi" in i["message"]] == ["soft"]


def test_retry_policy():
    hard = [{"severity": "hard"}]
    soft = [{"severity": "soft"}]
    assert checker.needs_retry(hard, 1) and checker.needs_retry(hard, 2) and not checker.needs_retry(hard, 3)
    assert checker.needs_retry(soft, 1) and not checker.needs_retry(soft, 2)
    assert not checker.needs_retry([], 1)
