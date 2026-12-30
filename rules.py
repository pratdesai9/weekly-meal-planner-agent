"""Hard food rules shared by the search tool and the plan checker.

Plain Python on purpose: these are safety limits (diet, allergies), so they must
give the same answer every time and be unit-testable, not depend on a prompt.
"""
import re

# The dataset's diet labels are not reliable on their own (e.g. a "Diabetic Friendly"
# recipe can contain chicken), so we also look at the ingredients.
_MEAT = r"chicken|mutton|lamb|goat|keema|pork|beef|bacon|ham|sausage|salami|turkey|duck|gelatin"
_SEAFOOD = (r"fish|prawns?|shrimps?|crabs?|lobster|squid|clams?|mussels?|oysters?|tuna|salmon|"
            r"sardines?|mackerel|pomfret|surmai|bangda|bombil|rawas|anchov(?:y|ies)|tisrya")
_EGG = r"eggs?|egg whites?|egg yolks?"
_DAIRY = r"milk|ghee|paneer|curd|yogurt|yoghurt|dahi|butter|cream|cheese|khoya|khoa|malai|buttermilk|honey"
_ONION_GARLIC = r"onions?|garlic|shallots?|spring onions?|leeks?"

DIETS = ["Any", "Vegetarian", "Eggetarian", "Vegan", "Non Vegetarian",
         "No Onion No Garlic (Sattvic)"]


def _has(pattern: str, text: str) -> bool:
    return re.search(rf"\b(?:{pattern})\b", text, re.I) is not None


# Some recipes have their ingredients only in Hindi; \b does not work well with
# Devanagari, so these are plain substring checks.
_HI_NON_VEG = ("चिकन", "मुर्गा", "मटन", "गोश्त", "कीमा", "मछली", "झींगा", "केकड़ा")
_HI_EGG = ("अंडा", "अंडे", "अण्डा", "अण्डे")
_NON_VEG_LABELS = {"Non Vegeterian", "Non Vegetarian", "High Protein Non Vegetarian"}


def diet_ok(recipe: dict, diet: str | None) -> bool:
    """Does this recipe fit the household's diet? `recipe` needs name, diet and ingredients_text.

    Uses both the dataset's diet label and the ingredients, and fails safe: if either
    says "not vegetarian", the recipe is out.
    """
    if not diet or diet in ("Any", "Non Vegetarian"):
        return True
    label = recipe.get("diet", "")
    text = f"{recipe.get('name', '')} {recipe.get('ingredients_text', '')}"
    # "Eggless", "Vegan" etc. in the name contain the words we search for, so drop them first.
    text = re.sub(r"\beggless\b|\bwithout egg\b|\bvegan\b", " ", text, flags=re.I)
    non_veg = (label in _NON_VEG_LABELS or _has(_MEAT, text) or _has(_SEAFOOD, text)
               or any(w in text for w in _HI_NON_VEG))
    egg = label == "Eggetarian" or _has(_EGG, text) or any(w in text for w in _HI_EGG)
    if diet == "Eggetarian":
        return not non_veg
    if diet == "Vegetarian":
        return not non_veg and not egg
    if diet == "Vegan":
        return not non_veg and not egg and (label == "Vegan" or not _has(_DAIRY, text))
    if diet.startswith("No Onion No Garlic"):
        return not non_veg and not egg and not _has(_ONION_GARLIC, text)
    return True


def excluded_by(recipe: dict, terms: list[str]) -> list[str]:
    """Which allergy / dislike terms appear in the recipe's name or ingredients?"""
    text = f"{recipe.get('name', '')} {recipe.get('ingredients_text', '')}".lower()
    return [t for t in terms if t.strip() and re.search(rf"\b{re.escape(_stem(t))}", text)]


def _stem(term: str) -> str:
    """'peanuts' -> 'peanut', 'tomatoes' -> 'tomato', so both forms match."""
    t = term.lower().strip()
    if t.endswith("oes") and len(t) > 5:
        return t[:-2]
    if t.endswith("s") and len(t) > 4:
        return t[:-1]
    return t
