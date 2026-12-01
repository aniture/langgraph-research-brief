from __future__ import annotations

import json

from langgraph.runtime import Runtime
from langgraph.types import Command, Send

from ..context import Ctx
from ..errors import JudgeOutputError
from ..llm import extract_json
from ..rubric import PASS_SCORE, RUBRIC_TEXT, check_section
from ..state import BriefState, Review, SectionReview, WorkerInput

MAX_REVISIONS = 2

SYSTEM = f"""You are a strict editor reviewing a research brief section by section.
{RUBRIC_TEXT}
Reply with JSON only: {{"sections": [{{"index": 0, "score": 7, "feedback": "..."}}, ...]}}"""


def route(state: BriefState, review: Review) -> Command:
    """Shared by the judge and its fallback handler, so both always route the same way.

    (An error handler's update does not follow the failed node's edges, so routing
    lives in a Command rather than in a conditional edge.)
    """
    revision = state.get("revision", 0)
    if review["weak"] and revision < MAX_REVISIONS:
        fb = {r["index"]: r["feedback"] for r in review["sections"]}
        sends = [Send("worker", WorkerInput(topic=state["topic"], index=i, question=state["questions"][i],
                                            revision=revision + 1, feedback=fb.get(i, "")))
                 for i in review["weak"]]
        return Command(update={"review": review, "revision": revision + 1}, goto=sends)
    return Command(update={"review": review}, goto="finalize")


def merge_reviews(questions: list[str], sections: dict, llm_scores: dict[int, dict]) -> Review:
    """LLM score AND deterministic checks: a section is weak if either flags it."""
    out: list[SectionReview] = []
    for i in range(len(questions)):
        issues = check_section(sections.get(i))
        llm = llm_scores.get(i)
        if llm is None:
            issues.append("judge returned no score")
            score, feedback = 0, ""
        else:
            score, feedback = int(llm.get("score", 0)), str(llm.get("feedback", ""))
            if score < PASS_SCORE:
                issues.append(f"judge score {score} < {PASS_SCORE}")
        out.append(SectionReview(index=i, score=score, issues=issues,
                                 feedback=feedback or "; ".join(issues)))
    return Review(judged_by="llm", sections=out, weak=[r["index"] for r in out if r["issues"]])


async def judge(state: BriefState, runtime: Runtime[Ctx]) -> Command:
    ctx = runtime.context
    revision = state.get("revision", 0)
    key = f"r{revision}"
    attempt = ctx.attempts.next(f"judge:{key}")
    questions, sections = state["questions"], state.get("sections", {})
    async with ctx.tracer.span("judge", key, attempt):
        await ctx.chaos.inject("judge", None, revision, attempt)
        payload = [{"index": i, "question": q, **(
            {k: sections[i][k] for k in ("status", "answer", "sources")} if i in sections
            else {"status": "failed", "answer": "", "sources": []})} for i, q in enumerate(questions)]
        raw = await ctx.llm.complete("judge", SYSTEM, f"Topic: {state['topic']}\n\nSections:\n"
                                     + json.dumps(payload, indent=1), {"sections": payload})
        try:
            scores = {int(s["index"]): s for s in extract_json(raw)["sections"]}
        except Exception as e:
            raise JudgeOutputError(f"unparseable judge output: {e}") from e
    review = merge_reviews(questions, sections, scores)
    ctx.tracer.record("judge", key, "ok", f"weak sections: {review['weak'] or 'none'}", attempt)
    return route(state, review)


def finalize(state: BriefState, runtime: Runtime[Ctx]) -> dict:
    review = state.get("review")
    weak = review["weak"] if review else []
    status = "approved_with_gaps" if weak else "approved"
    parts = [f"# Research brief: {state['topic']}\n"]
    for i, q in enumerate(state["questions"]):
        s = state.get("sections", {}).get(i)
        parts.append(f"## {i + 1}. {q}\n")
        if s and s["status"] == "ok" and i not in weak:
            parts.append(s["answer"] + "\n")
            parts.append("Sources: " + ", ".join(s["sources"]) + "\n")
        else:
            why = next((r["feedback"] for r in review["sections"] if r["index"] == i), "") if review else ""
            parts.append(f"> **GAP:** this section did not pass review ({why}).\n")
            if s and s["status"] == "ok":
                parts.append(s["answer"] + "\n")
    runtime.context.tracer.record("finalize", "brief", status, f"gaps: {weak or 'none'}")
    return {"status": status, "brief": "\n".join(parts)}
