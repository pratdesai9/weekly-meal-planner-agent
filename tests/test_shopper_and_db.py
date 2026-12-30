"""Shopper maths and the all-or-nothing save, no API calls:  pytest -q"""
from datetime import date, timedelta

import pytest

import config
import faults
import pantry_db
from agents import shopper
from agents.shopper import Ingredient


@pytest.fixture(autouse=True)
def temp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(config, "EXPORT_DIR", tmp_path / "exports")
    faults.set_active([])
    yield
    faults.set_active([])


def fake_recipes(monkeypatch):
    recipes = {"r1": {"id": "r1", "name": "Palak Dal", "servings": 2, "ingredients": ["palak", "toor dal"],
                      "ingredients_text": "..."},
               "r2": {"id": "r2", "name": "Paneer Sabzi", "servings": 4, "ingredients": ["paneer"],
                      "ingredients_text": "..."}}
    monkeypatch.setattr(shopper.rs, "get_recipe", recipes.get)
    rows = [Ingredient(recipe_id="r1", item="toor dal", quantity=100, unit="g", aisle="Lentils & Beans", is_staple=False),
            Ingredient(recipe_id="r1", item="garlic", quantity=4, unit="pcs", aisle="Vegetables & Fruits", is_staple=False),
            Ingredient(recipe_id="r1", item="salt", quantity=None, unit=None, aisle="Spices & Masalas", is_staple=True),
            Ingredient(recipe_id="r2", item="paneer", quantity=0.3, unit="kg", aisle="Dairy", is_staple=False),
            Ingredient(recipe_id="r2", item="garlic", quantity=1, unit="tbsp", aisle="Vegetables & Fruits", is_staple=False)]
    monkeypatch.setattr(shopper, "_parse_with_llm", lambda recipes: rows)


def test_grocery_scales_merges_and_subtracts_pantry(monkeypatch):
    fake_recipes(monkeypatch)
    soon = date.today() + timedelta(days=1)
    pantry = [{"name": "paneer", "quantity": 200, "unit": "g", "expiry": soon},
              {"name": "toor dal", "quantity": 1, "unit": "kg", "expiry": None}]
    out = shopper.build_grocery([{"recipe_id": "r1"}, {"recipe_id": "r2"}], servings=4, pantry=pantry)
    g = {row["item"]: row for row in out["grocery"]}
    assert g["paneer"]["status"] == "buy" and g["paneer"]["quantity"] == "100 g"   # 300 g needed - 200 g
    assert g["toor dal"]["status"] == "have"                                      # 200 g needed (x2), have 1 kg
    assert g["garlic"]["quantity"] == "8 pcs + 1 tbsp"                            # merged, r1 scaled x2
    assert g["salt"]["status"] == "staple: check"
    upd = {u["name"]: u for u in out["pantry_updates"]}
    assert upd["paneer"]["new_quantity"] == 0
    assert upd["toor dal"]["new_quantity"] == 0.8                                 # kg: 1 - 0.2


def test_grocery_falls_back_to_plain_parser(monkeypatch):
    fake_recipes(monkeypatch)
    monkeypatch.setattr(shopper, "_parse_with_llm", lambda r: (_ for _ in ()).throw(RuntimeError("down")))
    out = shopper.build_grocery([{"recipe_id": "r1"}], servings=2, pantry=[])
    assert {g["item"] for g in out["grocery"]} == {"palak", "toor dal"}
    assert "names only" in out["notes"][0]


def test_save_is_all_or_nothing():
    pantry_db.init_db()
    before = pantry_db.get_pantry()
    args = dict(thread_id="t", request={}, plan=[{"day": "Monday"}], grocery=[{"item": "x", "status": "buy"}],
                pantry_updates=[{"name": before[0]["name"], "new_quantity": 0}])
    faults.enable("export")
    with pytest.raises(faults.InjectedFault):
        pantry_db.apply_approved_changes(**args)
    assert pantry_db.get_pantry() == before and pantry_db.list_plans() == []
    assert not list(config.EXPORT_DIR.glob("*"))
    faults.set_active([])
    path = pantry_db.apply_approved_changes(**args)
    assert len(pantry_db.list_plans()) == 1 and len(pantry_db.get_pantry()) == len(before) - 1
    assert open(path).read().startswith("aisle,item,quantity,status,for_recipes")
