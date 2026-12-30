"""End-to-end evaluation: run every scenario through the whole agent, the way a user would.

    python evaluate.py              # all scenarios  -> eval_results.csv, eval_report.md
    python evaluate.py --only 1 9   # some scenarios
    python evaluate.py --judge      # also ask a judge model to grade each plan (1-5)

Each scenario gets its own empty database. The script plays the human: it swaps a
day when the scenario says so, approves the plan, then approves the changes.

Metrics:
  completed        reached "saved" (task completion, the handout's main measure)
  hard_violations  diet/allergy/dislike/repeat/unknown-recipe problems in the FINAL plan (must be 0)
  expiring_used    share of soon-expiring pantry items the plan uses
  attempts         planner runs before the first review (1 = right first time)
  plan_s / total_s seconds to the first review / to the end
  swap_ok          the swapped day changed and matches the request
  recovered        scenarios with a simulated failure still completed
  judge            (optional) plan quality 1-5 from a different model
"""
import argparse
import csv
import json
import shutil
import time
from datetime import date, datetime, timedelta
from pathlib import Path

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate

import config
import faults
import graph
import llm
import memory
import pantry_db
from agents import checker

ROOT = Path(__file__).parent
TMP = ROOT / "eval_runs" / "tmp"

JUDGE = ChatPromptTemplate.from_messages([
    ("system", "You grade weekly Indian meal plans. Reply with JSON only: "
               '{{"score": 1-5, "reason": "<one sentence>"}}. 5 = varied, sensible for the meal, '
               "fits every request and note, uses the expiring items. 1 = poor.\n"
               "Context: the recipe dataset tags main dishes as 'Lunch', 'Dinner' or 'Main Course' "
               "interchangeably, so do not penalise those tags; judge whether the DISH itself suits the "
               "meal (e.g. a porridge or snack is not a proper dinner). Quantities are scaled to the "
               "household later, so ignore servings. 'uses' lists the pantry items each dish really uses. "
               "If the plan notes say a filter was relaxed because nothing matched, do not penalise that."),
    ("human", "REQUEST: {request}\nEXPIRING PANTRY ITEMS: {expiring}\nPLAN NOTES: {notes}\nPLAN:\n{plan}"),
])


def isolate(scenario_id: int) -> None:
    """Point the app at a fresh, empty state folder for this scenario."""
    d = TMP / f"s{scenario_id}"
    shutil.rmtree(d, ignore_errors=True)
    config.STATE_DIR, config.EXPORT_DIR = d / "state", d / "exports"
    memory.checkpointer.cache_clear()
    memory.store.cache_clear()
    graph._graph = None


def drain(tid: str, **kw) -> dict:
    for _ in graph.run(tid, **kw):
        pass
    return graph.snapshot(tid)


def run_one(sc: dict, judge: bool) -> dict:
    isolate(sc["id"])
    today = date.today()
    pantry_db.init_db(seed=False)
    pantry_db.replace_pantry([{"name": n, "quantity": q, "unit": u,
                               "expiry": today + timedelta(days=d) if d is not None else None}
                              for n, q, u, d in sc["pantry"]])
    memory.save_prefs({**memory.DEFAULT_PREFS, **sc.get("prefs", {})})
    faults.set_active(sc.get("faults", []))

    tid, t0 = graph.new_thread_id(), time.time()
    row = {"id": sc["id"], "name": sc["name"], "faults": ",".join(sc.get("faults", [])),
           "completed": False, "error": ""}
    try:
        s = drain(tid, request=sc["request"])
        row["plan_s"] = round(time.time() - t0, 1)
        row["attempts"] = s["values"].get("attempts")
        if sw := sc.get("swap"):
            before = {p["day"]: p for p in s["values"]["plan"]}[sw["day"]]
            s = drain(tid, resume={"action": "swap", "swaps": [{"day": sw["day"], "note": sw["note"]}]})
            after = {p["day"]: p for p in s["values"]["plan"]}[sw["day"]]
            group = config.CUISINE_GROUPS.get(sw["expect_cuisine"], [sw["expect_cuisine"]])
            row["swap_ok"] = after["recipe_id"] != before["recipe_id"] and after["cuisine"] in group
        s = drain(tid, resume={"action": "approve"})
        if s["pending"] and s["pending"]["type"] == "approve_changes":
            s = drain(tid, resume={"action": "approve"})
            if s["pending"] and s["pending"].get("save_error") and sc.get("fault_clears_before_retry"):
                row["save_failed_first"] = True
                faults.set_active([])
                s = drain(tid, resume={"action": "approve"})
        v = s["values"]
        row["completed"] = v.get("status") == "done"
        req = v["request"]
        final_issues = checker.check_plan(v["plan"], req, v["prefs"], v["pantry"])
        row["hard_violations"] = sum(i["severity"] == "hard" for i in final_issues)
        row["soft_issues"] = sum(i["severity"] == "soft" for i in final_issues)
        expiring = [p["name"] for p in pantry_db.get_expiring(v["pantry"])]
        used = {u for p in v["plan"] for u in p.get("uses", [])}
        row["expiring_used"] = (round(sum(e in used for e in expiring) / len(expiring), 2)
                                if expiring else None)
        row["grocery_items"] = sum(g["status"] == "buy" for g in v.get("grocery", []))
        row["notes"] = " | ".join(v.get("notes", []))[:300]
        row["plan"] = " | ".join(f"{p['day'][:3]}: {p['name'][:45]} ({p['cuisine']}, {p['total_time']}m)"
                                 for p in v["plan"])
        if judge:
            g = (JUDGE | llm.judge_llm() | JsonOutputParser()).invoke({
                "request": json.dumps(req), "expiring": ", ".join(expiring) or "none",
                "notes": " | ".join(v.get("notes", [])) or "none",
                "plan": "\n".join(f"{p['day']}: {p['name']} ({p['cuisine']}, {p['total_time']} min, "
                                  f"uses: {', '.join(p.get('uses', [])) or 'nothing from pantry'})"
                                  for p in v["plan"])})
            row["judge"], row["judge_reason"] = g.get("score"), g.get("reason", "")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        faults.set_active([])
    row["total_s"] = round(time.time() - t0, 1)
    return row


def pct(vals) -> str:
    vals = [v for v in vals if v is not None]
    return f"{100 * sum(vals) / len(vals):.0f}% ({sum(vals)}/{len(vals)})" if vals else "n/a"


def report(rows: list[dict], judge: bool) -> str:
    plan_s = sorted(r.get("plan_s", 0) for r in rows if r.get("plan_s"))
    exp = [r["expiring_used"] for r in rows if r.get("expiring_used") is not None]
    faulty = [r for r in rows if r["faults"]]
    lines = [
        "# Evaluation report", "",
        f"{datetime.now():%Y-%m-%d %H:%M} · planner `{config.PLANNER_MODEL}` · shopper `{config.SHOPPER_MODEL}`"
        + (f" · judge `{config.JUDGE_MODEL}`" if judge else ""), "",
        "| Metric | Result | Target |", "|---|---|---|",
        f"| Task completed (plan saved) | {pct([r['completed'] for r in rows])} | ≥ 80% |",
        f"| Final plans with a hard violation | {sum(1 for r in rows if r.get('hard_violations'))} of {len(rows)} | 0 |",
        f"| Right first time (1 planner attempt) | {pct([r.get('attempts') == 1 for r in rows if r.get('attempts')])} | |",
        f"| Expiring items used (avg) | {100 * sum(exp) / max(len(exp), 1):.0f}% | ≥ 80% |",
        f"| Time to plan, median / max | {plan_s[len(plan_s) // 2] if plan_s else '-'}s / {plan_s[-1] if plan_s else '-'}s | < 180s |",
        f"| Swap honoured | {pct([r.get('swap_ok') for r in rows if 'swap_ok' in r])} | 100% |",
        f"| Recovered from simulated failures | {pct([r['completed'] for r in faulty])} | 100% |",
    ]
    if judge:
        js = [r["judge"] for r in rows if r.get("judge")]
        lines.append(f"| Judge plan quality ≥ 4 | {pct([j >= 4 for j in js])} · avg {sum(js) / max(len(js), 1):.1f}/5 | ≥ 80% |")
    lines += ["", "## Per scenario", "", "| # | Scenario | Done | Hard | Soft | Expiring | Attempts | Plan s | Notes |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['name']} | {'✅' if r['completed'] else '❌'} | {r.get('hard_violations', '-')} | "
                     f"{r.get('soft_issues', '-')} | {r.get('expiring_used', '-')} | {r.get('attempts', '-')} | "
                     f"{r.get('plan_s', '-')} | {(r['error'] or r.get('notes', ''))[:120]} |")
    lines += ["", "## Plans", ""] + [f"- **#{r['id']} {r['name']}:** {r.get('plan', r['error'])}" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    scenarios = json.load(open(ROOT / "scenarios.json"))
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in args.only]
    rows = []
    for sc in scenarios:
        r = run_one(sc, args.judge)
        rows.append(r)
        print(f"#{r['id']:>2} {'OK ' if r['completed'] else 'BAD'} hard={r.get('hard_violations')} "
              f"exp={r.get('expiring_used')} att={r.get('attempts')} {r.get('plan_s')}s  {r['name']} "
              f"{r['error']}", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(ROOT / "eval_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    text = report(rows, args.judge)
    (ROOT / "eval_report.md").write_text(text)
    (ROOT / "eval_runs").mkdir(exist_ok=True)
    (ROOT / "eval_runs" / f"{datetime.now():%Y%m%d-%H%M}.md").write_text(text)
    shutil.rmtree(TMP, ignore_errors=True)
    print(text)


if __name__ == "__main__":
    main()
