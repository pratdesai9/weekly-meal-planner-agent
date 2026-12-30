"""Load and clean the Kaggle CSV into simple recipe dicts (no Pinecone here)."""
import csv
import re

from langchain_core.documents import Document

csv.field_size_limit(10**8)

# Words that are quantities/units, not ingredient names.
_UNITS = {
    "cup", "cups", "teaspoon", "teaspoons", "tsp", "tablespoon", "tablespoons", "tbsp",
    "inch", "inches", "pinch", "sprig", "sprigs", "clove", "cloves", "grams", "g",
    "kg", "ml", "litre", "liter", "litres", "small", "medium", "large", "big", "handful",
    "few", "bunch", "piece", "pieces", "slice", "slices", "can", "pack", "packet", "stalk",
    "stalks", "leaves", "a", "an", "of", "to", "taste", "as", "required", "per", "needed",
}


def _clean(text: str) -> str:
    return (text or "").replace("﻿", "").strip()


def _cuisine(raw: str) -> str:
    """'Maharashtrian Recipes' -> 'Maharashtrian'."""
    return re.sub(r"\s*Recipes?$", "", _clean(raw)).strip()


def ingredient_name(item: str) -> str:
    """'1/2 cup Gram flour (besan)' -> 'gram flour besan' (keeps Hindi names like palak)."""
    item = item.split(" - ")[0]            # drop prep notes: "- peeled and grated"
    item = re.sub(r"[()]", " ", item)
    words = [w for w in re.split(r"\s+", item.lower())
             if w and not re.fullmatch(r"[\d/.\-½¼¾]+", w) and w not in _UNITS]
    return " ".join(words).strip(" ,.")


def load_recipes(path: str, limit: int | None = None) -> list[dict]:
    recipes, seen = [], set()
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for row in csv.DictReader(f):
            row = {_clean(k): v for k, v in row.items()}
            name = _clean(row["TranslatedRecipeName"])
            ingredients_raw = _clean(row["TranslatedIngredients"])
            if not ingredients_raw or name.lower() in seen:
                continue  # skip recipes with no ingredients, and duplicates
            seen.add(name.lower())
            ingredients = [n for n in (ingredient_name(i) for i in ingredients_raw.split(",")) if n]
            recipes.append({
                "id": f"recipe-{_clean(row['Srno'])}",
                "name": name,
                "cuisine": _cuisine(row["Cuisine"]),
                "course": _clean(row["Course"]),
                "diet": _clean(row["Diet"]),
                "total_time": int(_clean(row["TotalTimeInMins"]) or 0),
                "servings": int(_clean(row["Servings"]) or 0),
                "ingredients": sorted(set(ingredients)),
                "ingredients_text": ingredients_raw,
                "instructions": _clean(row["TranslatedInstructions"]),
                "url": _clean(row["URL"]),
            })
            if limit and len(recipes) >= limit:
                break
    return recipes


def text_to_embed(r: dict) -> str:
    """What the embedding model 'reads' for each recipe."""
    return (f"{r['name']}. {r['cuisine']} {r['course']}, {r['diet']}. "
            f"Ingredients: {', '.join(r['ingredients'])}. "
            f"{r['instructions'][:600]}")


def to_document(r: dict) -> Document:
    """One recipe -> one LangChain Document (= one chunk).

    page_content is what gets embedded; metadata is stored next to the vector
    so we can filter on it (cuisine, diet, time) and show it in answers.
    """
    return Document(
        id=r["id"],
        page_content=text_to_embed(r),
        metadata={
            "name": r["name"],
            "cuisine": r["cuisine"],
            "course": r["course"],
            "diet": r["diet"],
            "total_time": r["total_time"],
            "servings": r["servings"],
            "ingredients": r["ingredients"],
            "ingredients_text": r["ingredients_text"][:2000],
            "instructions": r["instructions"][:6000],
            "url": r["url"],
        },
    )
