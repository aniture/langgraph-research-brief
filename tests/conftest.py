import asyncio

import pytest

from research_brief import FakeLLM, Settings, run_pipeline
from research_brief.chaos import Chaos

# Fast settings: tiny backoff and timeout so chaos tests finish in well under a second each.
FAST = Settings(max_attempts=3, retry_interval=0.01, worker_timeout=0.3, llm_timeout=0.3)


@pytest.fixture
def run():
    """Synchronous helper: run(topic, llm=..., chaos=...) -> (state, tracer, llm)."""

    def _run(topic="quantum error correction", *, llm=None, chaos=Chaos(), **kw):
        llm = llm or FakeLLM()
        kw.setdefault("settings", FAST)
        state, tracer = asyncio.run(run_pipeline(topic, llm=llm, chaos=chaos, **kw))
        return state, tracer, llm

    return _run


def worker_events(tracer, index, revision=None):
    return [e for e in tracer.events if e.agent == "worker" and e.key.startswith(f"q{index}/")
            and (revision is None or e.key == f"q{index}/r{revision}")]
