"""Node-level error handlers (langgraph>=1.2). They run only after retries are exhausted."""

from __future__ import annotations

from langgraph.errors import NodeError
from langgraph.graph import END
from langgraph.runtime import Runtime
from langgraph.types import Command

from ..context import Ctx
from ..rubric import deterministic_review
from ..state import BriefState, Section, WorkerInput
from .judge import route
from .worker import task_key


def _err(e: NodeError) -> str:
    return f"{type(e.error).__name__}: {e.error}"


async def worker_failed(inp: WorkerInput, error: NodeError, runtime: Runtime[Ctx]) -> Command:
    """Turns a dead worker into a `failed` Section so siblings and the judge carry on.

    For a Send-dispatched task the handler receives that task's payload, so it knows
    exactly which sub-question failed. It must route to the judge explicitly: a
    handler's output doesn't follow the worker's `worker -> judge` edge, so if every
    worker in a round failed, the judge would otherwise never run. `goto="judge"`
    targets the same trigger as the static edge, so the judge still runs once.
    """
    key = task_key(inp)
    runtime.context.tracer.record("worker", key, "failed", f"gave up after retries ({type(error.error).__name__}) -> failed section")
    section = Section(index=inp["index"], question=inp["question"], status="failed", answer="",
                      sources=[], error=_err(error), revision=inp["revision"])
    return Command(update={"sections": {inp["index"]: section}}, goto="judge")


async def planner_failed(state: BriefState, error: NodeError, runtime: Runtime[Ctx]) -> Command:
    """No plan means nothing sensible to do: stop cleanly with a status, not a traceback."""
    runtime.context.tracer.record("planner", "plan", "stopped", f"run stopped: {_err(error)}")
    return Command(update={"status": "planner_failed", "error": _err(error)}, goto=END)


async def judge_failed(state: BriefState, error: NodeError, runtime: Runtime[Ctx]) -> Command:
    """Judge LLM down: fall back to deterministic checks and keep routing normally."""
    review = deterministic_review(state["questions"], state.get("sections", {}))
    runtime.context.tracer.record("judge", f"r{state.get('revision', 0)}", "fallback",
                                  f"deterministic rubric ({_err(error)}); weak: {review['weak'] or 'none'}")
    return route(state, review)
