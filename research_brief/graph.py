"""Graph assembly and the run entrypoint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send

from .chaos import Chaos
from .context import Ctx
from .errors import is_retryable
from .llm import LLM
from .nodes.handlers import judge_failed, planner_failed, worker_failed
from .nodes.judge import finalize, judge
from .nodes.planner import planner
from .nodes.worker import worker
from .state import BriefState, WorkerInput
from .trace import Tracer


@dataclass(frozen=True)
class Settings:
    max_attempts: int = 3           # per node invocation, including the first try
    retry_interval: float = 0.5     # first backoff; doubles each retry
    worker_timeout: float = 90.0    # seconds per worker attempt
    llm_timeout: float = 120.0      # planner / judge attempt

    def retry(self) -> RetryPolicy:
        # jitter off: deterministic timing in fake/chaos mode; real deployments may enable it.
        return RetryPolicy(max_attempts=self.max_attempts, initial_interval=self.retry_interval,
                           backoff_factor=2.0, jitter=False, retry_on=is_retryable)


def fan_out(state: BriefState) -> list[Send]:
    return [Send("worker", WorkerInput(topic=state["topic"], index=i, question=q, revision=0, feedback=""))
            for i, q in enumerate(state["questions"])]


def build_graph(settings: Settings = Settings(), checkpointer: BaseCheckpointSaver | None = None):
    retry = settings.retry()
    g = StateGraph(BriefState, context_schema=Ctx)
    g.add_node("planner", planner, retry_policy=retry, timeout=settings.llm_timeout,
               error_handler=planner_failed)
    g.add_node("worker", worker, retry_policy=retry, timeout=settings.worker_timeout,
               error_handler=worker_failed)
    g.add_node("judge", judge, retry_policy=retry, timeout=settings.llm_timeout,
               error_handler=judge_failed, destinations=("worker", "finalize"))
    g.add_node("finalize", finalize)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "judge")  # judge runs once, after every worker in the superstep
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


async def run_pipeline(
    topic: str | None,
    *,
    llm: LLM,
    chaos: Chaos = Chaos(),
    tracer: Tracer | None = None,
    settings: Settings = Settings(),
    db_path: str | None = None,
    thread_id: str = "default",
    resume: bool = False,
) -> tuple[dict[str, Any], Tracer]:
    """Runs (or resumes) one brief. The Tracer is created here, once, before the graph runs."""
    tracer = tracer or Tracer()
    ctx = Ctx(llm=llm, tracer=tracer, chaos=chaos)
    config = {"configurable": {"thread_id": thread_id}}

    async def _go(checkpointer):
        app = build_graph(settings, checkpointer)
        if resume:
            snap = await app.aget_state(config)
            if not snap.values:
                raise ValueError(f"no checkpoint for thread {thread_id!r}")
            if not snap.next:
                tracer.record("runner", thread_id, "resume", "already complete; nothing to do")
                return snap.values
            tracer.record("runner", thread_id, "resume", f"pending: {list(snap.next)}")
            inp = None
        else:
            if topic is None:
                raise ValueError("topic required unless resuming")
            inp = {"topic": topic}
        # durability="sync": each finished task's writes hit the DB before the run moves
        # on, so a hard crash loses at most the in-flight tasks. Only passed with a
        # checkpointer: langgraph 1.2.25 raises AttributeError for sync durability without one.
        kw = {"durability": "sync"} if checkpointer is not None else {}
        return await app.ainvoke(inp, config, context=ctx, **kw)

    if db_path:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(db_path) as cp:
            result = await _go(cp)
    else:
        result = await _go(None)
    return result, tracer
