"""Central settings, read from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).parent


def _list(name: str, default: str = "") -> list[str]:
    return [m.strip() for m in os.getenv(name, default).split(",") if m.strip()]


# ── API keys ────────────────────────────────────────────────────────────────
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# ── One model per agent (all via OpenRouter; IDs at https://openrouter.ai/models) ──
# Planner: a ReAct agent that calls tools -> needs reliable tool calling.
PLANNER_MODEL = os.getenv("PLANNER_MODEL", "anthropic/claude-haiku-5.5")
PLANNER_FALLBACK_MODELS = _list("PLANNER_FALLBACK_MODELS", "moonshotai/kimi-k3.2-flash")
# Shopper: turns free-text ingredient lines into structured rows -> cheap and fast is enough.
SHOPPER_MODEL = os.getenv("SHOPPER_MODEL", "deepseek/deepseek-v4.1-flash-1214")
SHOPPER_FALLBACK_MODELS = _list("SHOPPER_FALLBACK_MODELS", "mistralai/mistral-5-flash")
# Judge (evaluate.py only): a different model family from the ones being graded.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "z-ai/glm-5.4")

# ── Pinecone (the Week 2 indexes, reused as-is) ─────────────────────────────
INDEX_NAME = os.getenv("PINECONE_INDEX", "recipes-langchain")
SPARSE_INDEX_NAME = os.getenv("PINECONE_SPARSE_INDEX", "recipes-sparse")
NAMESPACE = "recipes"
EMBED_MODEL = "llama-text-embed-v2"
EMBED_DIM = 1024
SPARSE_EMBED_MODEL = "pinecone-sparse-english-v0"
CLOUD, REGION = "aws", "us-east-1"
HYBRID = os.getenv("HYBRID", "true").lower() == "true"
RRF_K = 60
TOP_K = 20          # candidates from Pinecone per search
SEARCH_RESULTS = 6  # how many the search tool shows the planner

CUISINE_GROUPS = {
    "Maharashtrian": ["Maharashtrian", "Malvani", "Konkan", "Goan"],
    "South Indian": ["South Indian", "Tamil Nadu", "Kerala", "Karnataka", "Andhra", "Chettinad"],
    "North Indian": ["North Indian", "Punjabi", "Awadhi", "Mughlai", "Kashmiri"],
}
# Which dataset "Course" labels count as a proper meal of each type.
MEAL_COURSES = {
    "Dinner": ["Dinner", "Lunch", "Main Course", "One Pot Dish"],
    "Lunch": ["Lunch", "Dinner", "Main Course", "One Pot Dish"],
    "Breakfast": ["South Indian Breakfast", "North Indian Breakfast", "Indian Breakfast",
                  "World Breakfast", "Brunch"],
}

# ── Agent limits (stop runaway loops and costs) ─────────────────────────────
MAX_CHECK_RETRIES = 2        # planner <-> checker loop
PLANNER_MAX_MODEL_CALLS = 25  # per planner run
PLANNER_MAX_TOOL_CALLS = 30
EXPIRING_SOON_DAYS = 3       # pantry items expiring within this many days must be used

# ── Local files ─────────────────────────────────────────────────────────────
DATA_FILE = ROOT / "data" / "IndianFoodDatasetCSV.csv"
STATE_DIR = Path(os.getenv("STATE_DIR", ROOT / "state"))       # SQLite files
EXPORT_DIR = Path(os.getenv("EXPORT_DIR", ROOT / "exports"))   # grocery CSVs
USER_ID = os.getenv("USER_ID", "household")                    # one household per app
