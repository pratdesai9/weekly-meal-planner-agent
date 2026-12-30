"""Switches that make things fail on purpose, to demo and test error handling.

    faults.enable("pinecone")       # Pinecone search raises -> retries, then local search
    faults.enable("planner_llm")    # main planner model is broken -> fallback model
    faults.enable("shopper_llm")    # shopper models are broken -> plain-Python ingredient parser
    faults.enable("export")         # grocery export fails -> the whole save is rolled back

Also settable from the environment:  FAULTS=pinecone,planner_llm
"""
import os

KNOWN = ("pinecone", "planner_llm", "shopper_llm", "export")
_active: set[str] = {f.strip() for f in os.getenv("FAULTS", "").split(",") if f.strip()}


def on(name: str) -> bool:
    return name in _active


def enable(*names: str) -> None:
    _active.update(names)


def set_active(names) -> None:
    _active.clear()
    _active.update(names or [])


def active() -> list[str]:
    return sorted(_active)


class InjectedFault(RuntimeError):
    """Raised by code paths that simulate an outage."""
