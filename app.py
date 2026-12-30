"""Streamlit app.  Run:  streamlit run app.py"""
import base64
import time
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Weekly Meal Planner Agent", page_icon="🍛", layout="wide")

import config  # noqa: E402
import faults  # noqa: E402
import graph  # noqa: E402
import memory  # noqa: E402
import pantry_db  # noqa: E402
import rules  # noqa: E402

pantry_db.init_db()

CUISINES = ["Maharashtrian", "Gujarati", "North Indian", "South Indian", "Bengali", "Rajasthani",
            "Goan", "Konkan", "Punjabi", "Kerala", "Indian", "Continental", "Asian"]
UNITS = ["", "g", "kg", "ml", "l", "pcs", "bunch", "packet"]

# ── Header ─────────────────────────────────────────────────────────────────
_svg = Path(__file__).parent / "assets" / "kitchen.svg"
if _svg.exists():
    st.markdown(f'<img src="data:image/svg+xml;base64,{base64.b64encode(_svg.read_bytes()).decode()}" '
                'alt="Fridge, cooking pot, calendar and a food package" '
                'style="width:100%;max-height:160px;object-fit:cover;border-radius:16px">',
                unsafe_allow_html=True)
st.title("🍛 Weekly Meal Planner Agent")
st.caption("Plans your week from ~6,700 Indian recipes, uses up what's expiring, writes the grocery "
           "list, and changes nothing until you approve.")

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Agent")
    st.markdown(f"**Planner:** `{config.PLANNER_MODEL}`  \n**Shopper:** `{config.SHOPPER_MODEL}`")
    if st.button("🆕 Start a new plan", width="stretch"):
        st.session_state.pop("thread_id", None)
        st.rerun()
    st.divider()
    st.header("🧪 Simulate failures")
    st.caption("For demos and testing: make a part of the system fail on purpose.")
    picked = st.multiselect("Break these", faults.KNOWN, default=faults.active(),
                            format_func={"pinecone": "Pinecone search", "planner_llm": "Planner main model",
                                         "shopper_llm": "Shopper models", "export": "Grocery export"}.get)
    faults.set_active(picked)
    if tid := st.session_state.get("thread_id"):
        st.divider()
        st.caption(f"Run id: `{tid}` (saved; survives a restart)")


def run_with_progress(label: str, **kwargs) -> None:
    """Run or resume the graph, showing each step live, then refresh the page."""
    with st.status(label, expanded=True) as box:
        try:
            for line in graph.run(st.session_state.thread_id, **kwargs):
                box.write(line)
            box.update(label="Done", state="complete", expanded=False)
        except Exception as e:  # a bug or an outage the agent could not handle
            box.update(label="Something went wrong", state="error")
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
    st.rerun()


def show_notes(values: dict) -> None:
    for n in values.get("notes", []):
        st.warning(n, icon="⚠️")


# ── Plan my week ───────────────────────────────────────────────────────────
def request_form() -> None:
    prefs = memory.get_prefs()
    with st.form("request"):
        c1, c2, c3 = st.columns(3)
        days = c1.multiselect("Days", graph.DAYS, default=graph.DAYS[:5])
        meal = c2.selectbox("Meal", ["Dinner", "Lunch", "Breakfast"])
        servings = c3.number_input("People", 1, 20, int(prefs["household_size"]))
        c4, c5, c6 = st.columns(3)
        diet = c4.selectbox("Diet", rules.DIETS, index=rules.DIETS.index(prefs["diet"])
                            if prefs["diet"] in rules.DIETS else 0)
        cuisines = c5.multiselect("Cuisines (optional)", CUISINES, default=prefs["favourite_cuisines"])
        max_time = c6.slider("Max cooking time (min)", 15, 120, 45, step=5)
        notes = st.text_input("Anything else?", placeholder="e.g. light dinners, one rice dish, kids eat too")
        if prefs["allergies"] or prefs["dislikes"]:
            st.caption("Always avoided: " + ", ".join(prefs["allergies"] + prefs["dislikes"]))
        go = st.form_submit_button("🧠 Plan my week", type="primary")
    if go:
        if not days:
            st.error("Pick at least one day.")
            return
        st.session_state.thread_id = graph.new_thread_id()
        run_with_progress("Planning your week…", request={
            "days": days, "meal": meal, "servings": servings, "diet": diet,
            "cuisines": cuisines or None, "max_time": max_time, "notes": notes})


def plan_review(values: dict, pending: dict) -> None:
    st.subheader("① Review the plan")
    st.caption(f"Planned in {pending.get('attempts', 1)} attempt(s). Approve it, or tick days to swap.")
    if pending.get("summary"):
        st.info(pending["summary"])
    show_notes(values)
    for i in pending["issues"]:
        st.warning(f"**{i['day'] or 'Plan'}:** {i['message']} (the agent could not fix this; "
                   "you can swap the day)", icon="🧪")
    swaps = []
    rnd = len(values.get("swaps", []))  # new widget keys each round, so ticks reset after a swap
    for p in pending["plan"]:
        with st.container(border=True):
            left, right = st.columns([3, 1.3])
            left.markdown(f"**{p['day']}** · [{p['name']}]({p['url']})  \n"
                          f"{p['cuisine']} · {p['course']} · {p['total_time']} min · {p['diet']}")
            if p["uses_expiring"]:
                left.markdown("Uses up: " + " ".join(f"`{u}`" for u in p["uses_expiring"]))
            left.caption(p["reason"])
            if right.checkbox("Swap this day", key=f"swap_{p['day']}_{rnd}"):
                note = right.text_input("What instead?", key=f"note_{p['day']}_{rnd}",
                                        placeholder="e.g. South Indian, no karela")
                swaps.append({"day": p["day"], "note": note})
    c1, c2, c3 = st.columns(3)
    if c1.button("✅ Approve plan", type="primary", disabled=bool(swaps), width="stretch"):
        run_with_progress("Building the grocery list…", resume={"action": "approve"})
    if c2.button(f"🔁 Swap {len(swaps)} day(s)", disabled=not swaps, width="stretch"):
        run_with_progress("Re-planning the swapped days…", resume={"action": "swap", "swaps": swaps})
    if c3.button("✖️ Cancel", width="stretch"):
        run_with_progress("Cancelling…", resume={"action": "cancel"})


def grocery_table(grocery: list[dict]) -> None:
    df = pd.DataFrame(grocery)
    if df.empty:
        st.write("Nothing needed.")
        return
    df["for_recipes"] = df["for_recipes"].map(lambda r: ", ".join(x.split(" Recipe")[0] for x in r))
    for status, title in [("buy", "🛒 To buy"), ("have", "✅ Already in your pantry"),
                          ("staple: check", "🧂 Staples: check you have them")]:
        part = df[df["status"] == status].drop(columns="status")
        if not part.empty:
            st.markdown(f"**{title}** ({len(part)})")
            st.dataframe(part, hide_index=True, width="stretch")


def approve_changes(values: dict, pending: dict) -> None:
    st.subheader("② Approve the changes")
    st.caption("Nothing has been saved yet. Approving does all of this at once; if any step fails, "
               "nothing is changed.")
    if pending.get("save_error"):
        st.error(f"Saving failed: {pending['save_error']} You can try again or cancel.", icon="❌")
    show_notes(values)
    st.markdown("**This week:** " + " · ".join(f"{p['day'][:3]}: {p['name'].split(' Recipe')[0]}"
                                              for p in pending["plan"]))
    grocery_table(pending["grocery"])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**🧺 Pantry changes**")
        if pending["pantry_updates"]:
            st.dataframe(pd.DataFrame(pending["pantry_updates"])[["name", "old", "change"]],
                         hide_index=True, width="stretch")
        else:
            st.caption("No pantry changes.")
    with c2:
        st.markdown("**🧠 Things I'll remember** (untick to skip)")
        learned = pending["learned"] or {}
        keep = {"dislikes": [], "avoid_recipes": []}
        for d in learned.get("dislikes", []):
            if st.checkbox(f"Never suggest `{d}`", value=True, key=f"mem_d_{d}"):
                keep["dislikes"].append(d)
        for r in learned.get("avoid_recipes", []):
            if st.checkbox(f"Don't suggest again: {r['name']}", value=True, key=f"mem_r_{r['id']}"):
                keep["avoid_recipes"].append(r)
        if not (learned.get("dislikes") or learned.get("avoid_recipes")):
            st.caption("Nothing new.")
    b1, b2 = st.columns(2)
    if b1.button("💾 Approve & save", type="primary", width="stretch"):
        run_with_progress("Saving…", resume={"action": "approve", "learned": keep})
    if b2.button("✖️ Cancel (save nothing)", width="stretch"):
        run_with_progress("Cancelling…", resume={"action": "cancel"})


def finished(values: dict) -> None:
    if values.get("status") == "done":
        secs = time.time() - values.get("started_at", time.time())
        st.success(f"Saved! Plan stored, pantry updated, grocery list exported. "
                   f"(Total time including your reviews: {secs / 60:.1f} min)", icon="✅")
        show_notes(values)
        for p in values["plan"]:
            st.markdown(f"- **{p['day']}**: [{p['name']}]({p['url']})")
        path = Path(values.get("export_path", ""))
        if path.exists():
            st.download_button("⬇️ Download grocery list (CSV)", path.read_bytes(), file_name=path.name,
                               mime="text/csv", type="primary")
        grocery_table(values["grocery"])
    else:
        st.info("Cancelled. Nothing was saved.", icon="✖️")
    if st.button("🆕 Plan another week"):
        st.session_state.pop("thread_id", None)
        st.rerun()


tab_plan, tab_pantry, tab_prefs, tab_history = st.tabs(
    ["🗓️ Plan my week", "🧺 Pantry", "👤 Household", "📜 History"])

with tab_plan:
    if "thread_id" not in st.session_state:
        request_form()
    else:
        snap = graph.snapshot(st.session_state.thread_id)
        values, pending = snap["values"], snap["pending"]
        if pending and pending["type"] == "plan_review":
            plan_review(values, pending)
        elif pending and pending["type"] == "approve_changes":
            approve_changes(values, pending)
        elif snap["finished"] and values:
            finished(values)
        else:
            st.session_state.pop("thread_id", None)
            st.rerun()

# ── Pantry ─────────────────────────────────────────────────────────────────
with tab_pantry:
    st.caption("What's at home. Items expiring within "
               f"{config.EXPIRING_SOON_DAYS} days must be used in the plan.")
    items = pantry_db.get_pantry()
    df = pd.DataFrame(items or [{"name": "", "quantity": None, "unit": "", "expiry": None}])
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    edited = st.data_editor(df, num_rows="dynamic", width="stretch", key="pantry_editor",
                            column_config={
                                "name": st.column_config.TextColumn("Item", required=True),
                                "quantity": st.column_config.NumberColumn("Qty", min_value=0),
                                "unit": st.column_config.SelectboxColumn("Unit", options=UNITS),
                                "expiry": st.column_config.DateColumn("Expires", min_value=date(2020, 1, 1))})
    soon = pantry_db.get_expiring(items)
    if soon:
        st.markdown("⏰ **Expiring soon:** " + ", ".join(
            f"`{p['name']}` ({(p['expiry'] - date.today()).days}d)" for p in soon))
    if st.button("💾 Save pantry"):
        rows = []
        for r in edited.to_dict("records"):
            if not str(r.get("name") or "").strip():
                continue
            exp = r.get("expiry")
            rows.append({"name": str(r["name"]), "quantity": None if pd.isna(r.get("quantity")) else float(r["quantity"]),
                         "unit": r.get("unit") or None, "expiry": None if pd.isna(exp) else exp})
        pantry_db.replace_pantry(rows)
        st.success("Pantry saved.")
        st.rerun()

# ── Household preferences (long-term memory) ───────────────────────────────
with tab_prefs:
    prefs = memory.get_prefs()
    st.caption("Long-term memory: used on every plan. The agent also learns from your swaps "
               "(after you approve).")
    with st.form("prefs"):
        c1, c2 = st.columns(2)
        size = c1.number_input("Household size", 1, 20, int(prefs["household_size"]))
        diet = c2.selectbox("Diet", rules.DIETS, index=rules.DIETS.index(prefs["diet"])
                            if prefs["diet"] in rules.DIETS else 0)
        allergies = st.text_input("Allergies (never suggest)", ", ".join(prefs["allergies"]))
        dislikes = st.text_input("Dislikes (never suggest)", ", ".join(prefs["dislikes"]))
        favs = st.multiselect("Favourite cuisines", CUISINES,
                              default=[c for c in prefs["favourite_cuisines"] if c in CUISINES])
        avoid_names = [r["name"] for r in prefs["avoid_recipes"]]
        keep = st.multiselect("Recipes not to suggest again", avoid_names, default=avoid_names)
        if st.form_submit_button("💾 Save preferences"):
            split = lambda s: sorted({x.strip().lower() for x in s.split(",") if x.strip()})  # noqa: E731
            memory.save_prefs({"household_size": size, "diet": diet, "allergies": split(allergies),
                               "dislikes": split(dislikes), "favourite_cuisines": favs,
                               "avoid_recipes": [r for r in prefs["avoid_recipes"] if r["name"] in keep]})
            st.success("Preferences saved.")

# ── History ────────────────────────────────────────────────────────────────
with tab_history:
    plans = pantry_db.list_plans()
    if not plans:
        st.caption("No saved plans yet.")
    for p in plans:
        with st.expander(f"#{p['id']} · {p['created_at'][:16].replace('T', ' ')} · "
                         f"{len(p['plan'])} days · {p['request'].get('meal', '')}"):
            for d in p["plan"]:
                st.markdown(f"- **{d['day']}**: {d['name']}")
            buy = [g["item"] for g in p["grocery"] if g["status"] == "buy"]
            st.caption("Bought: " + ", ".join(buy) if buy else "Nothing to buy")
