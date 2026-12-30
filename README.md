# 🍛 Weekly Meal Planner Agent

> My agent helps an Indian home cook **plan a week of meals and the grocery list** in a
> **Streamlit web app**, replacing the 30–45 minutes every weekend spent deciding what to cook,
> checking the fridge and writing a list (and the vegetables that still go to waste). It
> **searches ~6,700 recipes, checks the pantry, builds a varied plan that uses up expiring items,
> and works out what to buy** on its own using **5 read-only tools**, **hands off to the cook to
> approve the plan, and again before anything is saved, changed or exported**, and I'll know it
> works when a cook can get **a plan they accept in under 3 minutes, 8 times out of 10**, with
> **zero diet or allergy violations**.

Week 3 project (agentic systems), code track: **LangChain + LangGraph**, **OpenRouter**
(a different model per agent) and **Pinecone**. It builds on my Week 2 RAG app,
[what-can-i-cook-rag](https://github.com/pratdesai9/what-can-i-cook-rag): its hybrid recipe search
is now one of the agent's tools.

## How it works

```
START → load_context → planner ⇄ checker ──► ⏸ review ──approve──► shopper ──► ⏸ approve_changes
                         ▲    (fix, ≤2x)       │  │                               │approve   │cancel
                         └──── swap days ──────┘  └─cancel─► END                   ▼          ▼
                                                                execute ──ok──► END        END
                                                                   └─fails─► back to ⏸ approve_changes
```

| Step | Who | What happens |
|---|---|---|
| load_context | Python | Reads the pantry (SQLite) and household profile (long-term memory) |
| **planner** | ReAct agent (LLM + tools) | The model decides which searches to run, reads recipes, and returns one recipe per day in a fixed schema |
| **checker** | Plain-Python rules | Diet, allergies, dislikes, repeats, unknown recipes (hard); time limit, cuisine variety, unused expiring items (soft). Sends specific problems back to the planner |
| ⏸ **review** | Human | Approve, swap any days with a note ("something South Indian"), or cancel |
| **shopper** | Cheap LLM + Python | The LLM turns messy (sometimes Hindi) ingredient lines into clean rows; Python scales to household size, merges, and subtracts the pantry |
| ⏸ **approve_changes** | Human | Shows every change: plan to save, pantry updates, grocery export, things to remember. Nothing is written before this |
| **execute** | Python | One SQLite transaction + CSV export; all or nothing. If it fails, back to approval with the error |

### Tools (all read-only)
| Tool | What it does |
|---|---|
| `search_recipes(query, cuisine?, max_time?)` | Week 2 hybrid search (dense + sparse, RRF) with expiry-aware re-ranking. Diet, allergies and dislikes are applied **inside** the tool, so the model can't skip them. Loosens time, then cuisine, if nothing matches |
| `get_recipe_details(recipe_id)` | Full ingredients and servings |
| `get_pantry()` / `get_expiring_items(days)` | What's at home and what must be used first |
| `get_preferences()` | The household profile |

**Write actions are not tools.** The model cannot save, change the pantry or export at all.
The graph does those in `execute`, and only after the user approves.

### Memory
| What | How long | Where |
|---|---|---|
| The run: request, draft plan, swaps, checker feedback | One planning run; survives an app restart | LangGraph `SqliteSaver` checkpointer (`state/checkpoints.db`), keyed by run id |
| Pantry, saved plans | Permanent | `state/pantry.db` |
| Household profile: size, diet, allergies, dislikes, recipes swapped out | Across runs | LangGraph `SqliteStore` (`state/memory.db`). Learned from swap notes ("we never eat karela"), **only saved if the user approves** |

### When something breaks
| Failure | What the agent does | Try it |
|---|---|---|
| Search finds nothing | Loosens the time limit, then the cuisine, and tells the user. Diet and allergies are never loosened | Scenario 7 |
| Pinecone down | 2 retries with backoff, then keyword search over the local recipe CSV, with a warning | Sidebar → *Simulate failures* |
| Planner model down / rate-limited | `ModelFallbackMiddleware` switches to the backup model; the app says so | ″ |
| Planner loops or never gives a valid plan | `ModelCallLimitMiddleware` / `ToolCallLimitMiddleware` stop it; schema errors go back to the model; last resort: a plan built from the best search results | |
| Plan breaks a rule | Checker sends specific problems back (hard: up to 2 retries; soft: 1). Anything left is shown to the user | |
| Shopper models down | Plain-Python ingredient parser: names only, with a warning | ″ |
| Saving fails | Transaction rolled back, temp CSV deleted, back to approval with the error | ″ |

### Models (all through OpenRouter, one per job)
| Agent | Model | Why |
|---|---|---|
| Planner | `anthropic/claude-haiku-5.5` (backup `moonshotai/kimi-k3.2-flash`) | Reliable tool calling, cheap |
| Shopper and learner | `deepseek/deepseek-v4.1-flash-1214` (backup `mistralai/mistral-5-flash`) | Simple structured extraction, very cheap |
| Judge (evaluation only) | `z-ai/glm-5.4` | A different model family from the ones being graded |

A planning run costs about $0.01.

## Files
| File | What it does |
|---|---|
| `graph.py` | The LangGraph state machine, pauses, routing; `run()` / `snapshot()` helpers |
| `agents/planner.py` | ReAct planner (`create_agent` + middleware + `ToolStrategy` schema) and its fallback |
| `agents/checker.py` | Rule-based plan checker and retry policy |
| `agents/shopper.py` | Grocery list and pantry updates |
| `agents/learner.py` | Learns lasting dislikes from swap notes |
| `tools.py` | The planner's read-only tools |
| `rules.py` | Diet and exclusion rules, shared by the search tool and the checker |
| `recipe_search/` | Week 2 code (`recipes.py`, `vectorstore.py`, `rerank.py`, `ingest.py`) + `search.py` (retries, local fallback, filter relaxation) |
| `pantry_db.py` | SQLite pantry and plans; the all-or-nothing save |
| `memory.py` | Checkpointer and long-term store |
| `faults.py` | Switches that break things on purpose, for demos and tests |
| `app.py` | Streamlit app: Plan my week · Pantry · Household · History |
| `evaluate.py`, `scenarios.json` | 14 end-to-end scenarios → `eval_report.md` (history in `eval_runs/`) |
| `tests/` | Fast unit tests, no API calls (`pytest -q`) |

## Setup
1. Keys: Pinecone (app.pinecone.io) and OpenRouter (openrouter.ai; set a credit limit).
2. `cp .env.example .env` and fill it in.
3. Data: download the [Indian Food Dataset](https://www.kaggle.com/datasets/sukhmandeepsinghbrar/indian-food-dataset)
   and put `IndianFoodDatasetCSV.csv` in `data/`.
4. Install (Python 3.12):
   ```bash
   uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
   source .venv/bin/activate
   ```
5. Pinecone indexes: if you already ran the Week 2 project, nothing to do. Otherwise
   `python -m recipe_search.ingest`.

## Run
```bash
streamlit run app.py      # the app, at http://localhost:8501
python graph.py           # a 3-day plan in the terminal (auto-approves the plan, cancels the save)
pytest -q                 # unit tests (no API calls)
python evaluate.py --judge  # 14 end-to-end scenarios → eval_report.md
```

## Evaluation
See [`eval_report.md`](eval_report.md). The scenarios cover diets (vegan, sattvic, eggetarian),
allergies and dislikes, impossible filters, many expiring items, a swap, a 7-day plan, and one
simulated failure of each kind.

## Data
[Indian Food Dataset on Kaggle](https://www.kaggle.com/datasets/sukhmandeepsinghbrar/indian-food-dataset),
originally scraped from Archana's Kitchen. Used for learning and demos only.
