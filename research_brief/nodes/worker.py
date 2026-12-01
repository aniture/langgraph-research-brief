from __future__ import annotations

from langgraph.runtime import Runtime

from ..context import Ctx
from ..llm import extract_json
from ..state import Section, WorkerInput

SYSTEM = """You are a research analyst answering one sub-question of a larger brief.
Write 80-200 words of specific, evidence-based prose and cite sources.
Reply with JSON only: {"answer": "...", "sources": ["url or citation", ...]}"""


def task_key(inp: WorkerInput) -> str:
    return f"q{inp['index']}/r{inp['revision']}"


async def worker(inp: WorkerInput, runtime: Runtime[Ctx]) -> dict:
    """Answers one sub-question.

    Raises only for things worth retrying (transient errors, timeouts). Bad *output*
    is not an exception: it becomes a `malformed` Section, because retrying the same
    prompt is unlikely to help and the judge can send it back with feedback instead.
    """
    ctx = runtime.context
    key = task_key(inp)
    attempt = ctx.attempts.next(f"worker:{key}")
    async with ctx.tracer.span("worker", key, attempt):
        await ctx.chaos.inject("worker", inp["index"], inp["revision"], attempt)
        user = f"Topic: {inp['topic']}\nSub-question: {inp['question']}"
        if inp["feedback"]:
            user += f"\nReviewer feedback on your previous draft: {inp['feedback']}"
        raw = await ctx.llm.complete("worker", SYSTEM, user, dict(inp))
        raw = ctx.chaos.corrupt("worker", inp["index"], inp["revision"], attempt, raw)

    base = dict(index=inp["index"], question=inp["question"], revision=inp["revision"])
    try:
        data = extract_json(raw)
        answer, sources = data["answer"], data.get("sources", [])
        if not isinstance(answer, str) or not isinstance(sources, list):
            raise TypeError("answer must be str and sources a list")
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:80]}"
        ctx.tracer.record("worker", key, "malformed", err, attempt)
        section = Section(**base, status="malformed", answer=raw[:200], sources=[], error=err)
    else:
        ctx.tracer.record("worker", key, "ok", attempt=attempt)
        section = Section(**base, status="ok", answer=answer, sources=[str(s) for s in sources], error=None)
    return {"sections": {inp["index"]: section}}
