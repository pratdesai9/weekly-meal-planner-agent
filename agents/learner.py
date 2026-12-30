"""Learns lasting preferences from the user's swaps, for long-term memory.

  - Every recipe the user swapped out -> avoid it next time (no LLM needed).
  - The user's swap notes ("no karela please", "kids don't eat baingan") -> the
    cheap model pulls out ingredients to avoid. "Make it South Indian" is a
    one-off request, not a dislike, so nothing is learned from it.
These are only PROPOSED: they are saved after the user approves (graph.execute).
"""
from pydantic import BaseModel, Field

import llm


class Dislikes(BaseModel):
    dislikes: list[str] = Field(default_factory=list, description=(
        "Ingredients the household says it NEVER eats or does not like in general, lowercase, "
        "as written (e.g. 'karela', 'baingan'). Empty if the note only asks for a one-off change."))


PROMPT = """Read the user's notes from swapping recipes in a meal plan. List only LASTING dislikes:
ingredients they say they never eat, don't like, or are allergic to ("we don't like karela",
"kids won't eat baingan", "no mushrooms ever").
One-off requests are NOT dislikes: "no paneer this time", "something lighter", "no dal today",
"make it South Indian", "no paneer, something South Indian" -> empty list.

Notes:
{notes}"""


def learn(swaps: list[dict], current_prefs: dict) -> dict:
    """swaps: [{"day", "recipe_id", "name", "note"}] -> {"dislikes": [...], "avoid_recipes": [...]}"""
    avoid = [{"id": s["recipe_id"], "name": s["name"]} for s in swaps]
    notes = [s["note"] for s in swaps if s.get("note")]
    dislikes: list[str] = []
    if notes:
        try:
            out = llm.structured_shopper(Dislikes).invoke(
                PROMPT.format(notes="\n".join(f"- {n}" for n in notes)))
            dislikes = [d.lower().strip() for d in out.dislikes if d.strip()]
        except Exception:
            pass  # memory is nice-to-have; never fail the run because of it
    known = set(current_prefs.get("dislikes", []))
    return {"dislikes": [d for d in dislikes if d not in known], "avoid_recipes": avoid}
