"""The tracer is one shared object, and concurrent workers don't interleave output."""

import asyncio
import io
import re

from research_brief import FakeLLM, Tracer, run_pipeline
from research_brief.chaos import Chaos, _f
from conftest import FAST


class JitterLLM(FakeLLM):
    """Workers finish in reverse order with real awaits, forcing interleaving on the loop."""

    def __init__(self):
        super().__init__(n_questions=5)

    async def complete(self, role, system, user, meta):
        if role == "worker":
            await asyncio.sleep(0.01 * (5 - meta["index"]))
        return await super().complete(role, system, user, meta)


def test_single_shared_tracer_and_whole_lines(monkeypatch):
    buf = io.StringIO()
    tracer = Tracer(live=True, stream=buf)
    seen = set()

    import research_brief.graph as g
    orig = g.worker

    async def spy(inp, runtime):
        seen.add(id(runtime.context.tracer))
        return await orig(inp, runtime)

    monkeypatch.setattr(g, "worker", spy)
    chaos = Chaos((_f("transient", "worker", 2, attempts={1}),))
    state, out = asyncio.run(run_pipeline("t", llm=JitterLLM(), chaos=chaos, tracer=tracer, settings=FAST))

    assert out is tracer and seen == {id(tracer)}  # every worker got the same object
    lines = buf.getvalue().splitlines()
    assert len(lines) == len(tracer.events)  # one line per event, none split or merged
    line_re = re.compile(r"^\[\s*\d+\.\d{3}s\] \S+\s+\S+\s+(#\d+)?\s+\S+")
    assert all(line_re.match(l) for l in lines), lines
    # Workers really ran concurrently: their events interleave in arrival order...
    worker_keys = [e.key for e in tracer.events if e.agent == "worker"]
    assert worker_keys != sorted(worker_keys)
    # ...but per task, the sequence is still causal.
    for i in range(5):
        seq = [(e.attempt, e.status) for e in tracer.events if e.key == f"q{i}/r0"]
        assert seq[0] == (1, "start") and seq[-1][1] == "ok"
    # Summary groups by task, one row each, regardless of arrival order.
    summary = tracer.summary()
    assert summary.count("q2/r0") == 1 and "retried after error" in summary
