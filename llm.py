"""Chat models for each agent. All go through OpenRouter's OpenAI-compatible API."""
from functools import lru_cache

from langchain_openai import ChatOpenAI

import config
import faults


def make_llm(model: str, temperature: float = 0.2, timeout: int = 60) -> ChatOpenAI:
    # max_retries: the client itself waits and retries on 429 / 5xx before giving up.
    return ChatOpenAI(model=model, base_url=config.OPENROUTER_BASE_URL,
                      api_key=config.OPENROUTER_API_KEY, temperature=temperature,
                      timeout=timeout, max_retries=2)


def planner_models() -> list[ChatOpenAI]:
    """Main planner model first, then fallbacks (used by ModelFallbackMiddleware).

    If the 'planner_llm' fault is switched on, the main model gets a bogus ID so
    the call fails and we can watch the fallback take over.
    """
    main = "does-not-exist/broken-model" if faults.on("planner_llm") else config.PLANNER_MODEL
    return [make_llm(m) for m in [main, *config.PLANNER_FALLBACK_MODELS]]


def structured_shopper(schema):
    """Cheap model that must answer in `schema`, with each fallback model tried in turn.

    If the 'shopper_llm' fault is on, every model is broken, to test the plain-Python fallback.
    """
    ids = [config.SHOPPER_MODEL, *config.SHOPPER_FALLBACK_MODELS]
    if faults.on("shopper_llm"):
        ids = ["does-not-exist/broken-model"]
    chains = [make_llm(m, temperature=0).with_structured_output(schema, method="function_calling")
              for m in ids]
    return chains[0].with_fallbacks(chains[1:]) if len(chains) > 1 else chains[0]


@lru_cache
def judge_llm() -> ChatOpenAI:
    return make_llm(config.JUDGE_MODEL, temperature=0)
