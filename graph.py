"""The meal-planning agent as a LangGraph state machine.

START → load_context → planner ⇄ checker ──► ⏸ review ──approve──► shopper ──► ⏸ approve_changes
                         ▲    (fix, ≤2x)       │  │                               │approve   │cancel
                         └──── swap days ──────┘  └─cancel─► END                   ▼          ▼
                                                                execute ──ok──► END        END
                                                                   └─fails─► back to ⏸ approve_changes

- planner:  ReAct agent (agents/planner.py) – the model decides which searches to run
- checker:  plain-Python rules (agents/checker.py) – sends problems back to the planner
- review / approve_changes: human-in-the-loop pauses using interrupt(); the run is
  saved by the SQLite checkpointer, so it can be resumed later, even after a restart
- shopper:  grocery list + pantry updates (agents/shopper.py) + preferences to learn
- execute:  the ONLY node that writes anything, and only after approval
"""
import time
import uuid
from typing import Annotated, Iterator, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

import memory
import pantry_db
from agents import checker, learner, planner, shopper
from tools import _emit

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _add_unique(old: list[str], new: list[str]) -> list[str]:
    """Reducer for `notes`: append, but never show the same warning twice."""
    return old + [n for n in new if n not in old]


class PlanState(TypedDict, total=False):
    # input
    request: dict            # days, meal, servings, diet, cuisines, max_time, notes
    # loaded context
    pantry: list[dict]
    prefs: dict
    # planning loop
    days_to_plan: list[str]
    plan: list[dict]         # one entry per day (see planner.enrich)
    summary: str
    issues: list[dict]
    attempts: int
    retry: bool
    feedback: str
    swaps: list[dict]        # every day the user swapped out, for learning
    review_action: str
    # shopping and saving
    grocery: list[dict]
    pantry_updates: list[dict]
    learned: dict
    approve_action: str
    save_error: str
    export_path: str
    # bookkeeping
    status: str              # planning | review | approve | done | cancelled
    notes: Annotated[list[str], _add_unique]   # warnings shown to the user (appended once)
    started_at: float


def _order(plan: list[dict], days: list[str]) -> list[dict]:
    return sorted(plan, key=lambda p: days.index(p["day"]) if p["day"] in days else 99)


# ── Nodes ──────────────────────────────────────────────────────────────────
def load_context(state: PlanState) -> dict:
    pantry_db.init_db()
    prefs = memory.get_prefs()
    req = dict(state["request"])
    req.setdefault("meal", "Dinner")
    req["servings"] = req.get("servings") or prefs["household_size"]
    req["diet"] = req.get("diet") or prefs["diet"]
    req["days"] = [d for d in DAYS if d in req.get("days", DAYS[:5])]
    _emit("📋 Loaded pantry and household preferences")
    return {"request": req, "pantry": pantry_db.get_pantry(), "prefs": prefs,
            "days_to_plan": req["days"], "plan": [], "attempts": 0, "issues": [], "swaps": [],
            "feedback": "", "status": "planning", "started_at": time.time()}


def plan_node(state: PlanState) -> dict:
    out = planner.run_planner(state)
    redo = set(state["days_to_plan"])
    kept = [p for p in state.get("plan", []) if p["day"] not in redo]
    plan = _order(kept + out["picks"], state["request"]["days"])
    return {"plan": plan, "summary": out["summary"] or state.get("summary", ""),
            "attempts": state.get("attempts", 0) + 1, "notes": out["notes"]}


def check_node(state: PlanState) -> dict:
    issues = checker.check_plan(state["plan"], state["request"], state["prefs"], state["pantry"])
    retry = checker.needs_retry(issues, state["attempts"])
    if issues:
        _emit(f"🧪 Checker found {len(issues)} issue(s)" + (", sending back to planner" if retry else ""))
    else:
        _emit("🧪 Checker: plan passes every rule")
    update = {"issues": issues, "retry": retry}
    if retry:
        bad_days = {i["day"] for i in issues if i["day"]}
        plan_level = any(i["day"] is None for i in issues)
        update["days_to_plan"] = (state["request"]["days"] if plan_level or not bad_days
                                  else [d for d in state["request"]["days"] if d in bad_days])
    return update


def review_node(state: PlanState) -> dict:
    """⏸ Human review #1: approve the plan, swap some days, or cancel."""
    answer = interrupt({"type": "plan_review", "plan": state["plan"], "issues": state["issues"],
                        "summary": state.get("summary", ""), "attempts": state["attempts"]})
    action = answer.get("action", "approve")
    if action == "swap" and answer.get("swaps"):
        by_day = {p["day"]: p for p in state["plan"]}
        swaps = [{"day": s["day"], "recipe_id": by_day[s["day"]]["recipe_id"],
                  "name": by_day[s["day"]]["name"], "note": (s.get("note") or "").strip()}
                 for s in answer["swaps"] if s["day"] in by_day]
        feedback = "\n".join(f"- Replace {s['day']} ({s['name']}): "
                             f"{s['note'] or 'the user wants something different'}" for s in swaps)
        # Don't offer the swapped-out recipes again in this run (saved for good only after approval).
        prefs = dict(state["prefs"])
        prefs["avoid_recipes"] = prefs.get("avoid_recipes", []) + [
            {"id": s["recipe_id"], "name": s["name"]} for s in swaps]
        return {"review_action": "swap", "swaps": state.get("swaps", []) + swaps, "prefs": prefs,
                "days_to_plan": [s["day"] for s in swaps], "feedback": feedback,
                "attempts": 0, "issues": [], "status": "planning"}
    if action == "cancel":
        return {"review_action": "cancel", "status": "cancelled"}
    return {"review_action": "approve", "status": "shopping", "feedback": ""}


def shop_node(state: PlanState) -> dict:
    out = shopper.build_grocery(state["plan"], state["request"]["servings"], state["pantry"])
    learned = learner.learn(state.get("swaps", []), memory.get_prefs())
    return {"grocery": out["grocery"], "pantry_updates": out["pantry_updates"],
            "learned": learned, "notes": out["notes"]}


def approve_node(state: PlanState) -> dict:
    """⏸ Human review #2: every write is listed; nothing happens until approved."""
    answer = interrupt({"type": "approve_changes", "plan": state["plan"], "grocery": state["grocery"],
                        "pantry_updates": state["pantry_updates"], "learned": state["learned"],
                        "save_error": state.get("save_error", "")})
    action = answer.get("action", "cancel")
    update = {"approve_action": action, "status": "approve" if action == "approve" else "cancelled"}
    if "learned" in answer:  # the user unticked some memory items
        update["learned"] = answer["learned"]
    return update


def execute_node(state: PlanState, config: RunnableConfig) -> dict:  # LangGraph passes the run config
    thread_id = config["configurable"].get("thread_id", "")
    try:
        path = pantry_db.apply_approved_changes(
            thread_id=thread_id, request=state["request"], plan=state["plan"],
            grocery=state["grocery"], pantry_updates=state["pantry_updates"])
    except Exception as e:
        _emit(f"❌ Saving failed, nothing was changed: {e}")
        return {"save_error": f"{type(e).__name__}: {e}. Nothing was changed.", "status": "approve"}
    notes = []
    learned = state.get("learned") or {}
    if learned.get("dislikes") or learned.get("avoid_recipes"):
        try:
            memory.save_prefs(memory.merge_learned(memory.get_prefs(), learned))
        except Exception as e:  # the plan is saved; memory is a bonus
            notes.append(f"Could not update preferences: {e}")
    _emit("💾 Saved plan, updated pantry, exported grocery list")
    return {"export_path": path, "save_error": "", "status": "done", "notes": notes}


# ── Routing ────────────────────────────────────────────────────────────────
def after_check(state: PlanState) -> str:
    return "planner" if state["retry"] else "review"


def after_review(state: PlanState) -> str:
    return {"swap": "planner", "cancel": END}.get(state["review_action"], "shopper")


def after_approve(state: PlanState) -> str:
    return "execute" if state["approve_action"] == "approve" else END


def after_execute(state: PlanState) -> str:
    return "approve_changes" if state.get("save_error") else END


def build_graph(checkpointer=None):
    g = StateGraph(PlanState)
    g.add_node("load_context", load_context)
    g.add_node("planner", plan_node)
    g.add_node("checker", check_node)
    g.add_node("review", review_node)
    g.add_node("shopper", shop_node)
    g.add_node("approve_changes", approve_node)
    g.add_node("execute", execute_node)

    g.add_edge(START, "load_context")
    g.add_edge("load_context", "planner")
    g.add_edge("planner", "checker")
    g.add_conditional_edges("checker", after_check, ["planner", "review"])
    g.add_conditional_edges("review", after_review, ["planner", "shopper", END])
    g.add_edge("shopper", "approve_changes")
    g.add_conditional_edges("approve_changes", after_approve, ["execute", END])
    g.add_conditional_edges("execute", after_execute, ["approve_changes", END])
    return g.compile(checkpointer=checkpointer or memory.checkpointer(), store=memory.store())


# ── Helpers for the app and evaluate.py ────────────────────────────────────
_graph = None


def graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


NODE_LABELS = {"load_context": "📋 Context loaded", "planner": "🧠 Planner finished",
               "checker": "🧪 Check done", "shopper": "🛒 Grocery list ready"}


def run(thread_id: str, request: dict | None = None, resume: dict | None = None) -> Iterator[str]:
    """Start (request=...) or resume (resume=...) a run. Yields progress lines until the
    next pause or the end. Read the result with snapshot(thread_id)."""
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    payload = Command(resume=resume) if resume is not None else {"request": request}
    for ns, mode, chunk in graph().stream(payload, cfg, stream_mode=["updates", "custom"],
                                          subgraphs=True):
        if mode == "custom" and isinstance(chunk, dict) and "event" in chunk:
            yield chunk["event"]
        elif mode == "updates" and not ns:
            for node in chunk:
                if node in NODE_LABELS:
                    yield NODE_LABELS[node]


def snapshot(thread_id: str) -> dict:
    """Current state + the pending pause (if any) for a run."""
    snap = graph().get_state({"configurable": {"thread_id": thread_id}})
    pending = snap.interrupts[0].value if snap.interrupts else None
    return {"values": snap.values, "pending": pending, "finished": not snap.next}


def new_thread_id() -> str:
    return f"plan-{uuid.uuid4().hex[:8]}"


if __name__ == "__main__":
    # Terminal demo:  python graph.py   (approves everything automatically)
    tid = new_thread_id()
    for line in run(tid, request={"days": DAYS[:3], "max_time": 45, "notes": "light dinners"}):
        print(line)
    s = snapshot(tid)
    for p in s["values"]["plan"]:
        print(f"{p['day']:<9} {p['name']}  [{p['cuisine']}, {p['total_time']} min] uses={p['uses_expiring']}")
    print("issues:", s["values"]["issues"])
    for line in run(tid, resume={"action": "approve"}):
        print(line)
    s = snapshot(tid)
    print("to buy:", [g["item"] for g in s["values"]["grocery"] if g["status"] == "buy"])
    print("pantry:", s["values"]["pantry_updates"])
    print("learned:", s["values"]["learned"])
    print("(not saving: cancelling the final approval in this demo)")
    for line in run(tid, resume={"action": "cancel"}):
        print(line)
