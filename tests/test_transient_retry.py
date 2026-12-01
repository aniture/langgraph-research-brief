from conftest import worker_events

from research_brief.chaos import Chaos, _f


def test_transient_worker_error_is_retried_and_recovers(run):
    chaos = Chaos((_f("transient", "worker", 0, attempts={1, 2}),))
    state, tracer, _ = run(chaos=chaos)
    assert state["status"] == "approved"
    assert state["sections"][0]["status"] == "ok"
    statuses = [(e.attempt, e.status) for e in worker_events(tracer, 0) if e.status != "start"]
    assert statuses == [(1, "error"), (2, "error"), (3, "ok")]
    # siblings untouched: exactly one attempt each
    for i in (1, 2, 3):
        assert max(e.attempt for e in worker_events(tracer, i)) == 1


def test_non_retryable_exception_is_not_retried(run):
    """Only TransientLLMError/NodeTimeoutError retry; a bug goes straight to the handler."""
    from research_brief import FakeLLM

    class Buggy(FakeLLM):
        async def complete(self, role, system, user, meta):
            if role == "worker" and meta["index"] == 1:
                raise KeyError("bug")
            return await super().complete(role, system, user, meta)

    state, tracer, _ = run(llm=Buggy())
    assert max(e.attempt for e in worker_events(tracer, 1)) == 1
    assert state["sections"][1]["status"] == "failed"
