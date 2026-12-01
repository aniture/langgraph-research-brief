from __future__ import annotations

from langgraph.runtime import Runtime

from ..context import Ctx
from ..errors import PlannerError
from ..llm import extract_json
from ..state import BriefState

SYSTEM = """You are a research planner. Split the topic into 3-5 distinct, non-overlapping
sub-questions that together cover it. Reply with JSON only: {"questions": ["...", ...]}"""


async def planner(state: BriefState, runtime: Runtime[Ctx]) -> dict:
    ctx = runtime.context
    attempt = ctx.attempts.next("planner")
    async with ctx.tracer.span("planner", "plan", attempt):
        await ctx.chaos.inject("planner", None, 0, attempt)
        raw = await ctx.llm.complete("planner", SYSTEM, f"Topic: {state['topic']}", {"topic": state["topic"]})
        try:
            questions = extract_json(raw)["questions"]
        except Exception as e:
            raise PlannerError(f"unparseable plan: {e}") from e
        if not (isinstance(questions, list) and 3 <= len(questions) <= 5
                and all(isinstance(q, str) and q.strip() for q in questions)):
            raise PlannerError(f"plan must have 3-5 non-empty questions, got {questions!r}")
        ctx.tracer.record("planner", "plan", "ok", f"{len(questions)} sub-questions", attempt)
    return {"questions": questions, "sections": {}, "revision": 0, "status": "running", "error": None}
