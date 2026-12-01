from conftest import worker_events

from research_brief.chaos import Chaos, _f


def test_hung_worker_times_out_and_retry_succeeds(run):
    chaos = Chaos((_f("hang", "worker", 1, attempts={1}),))
    state, tracer, _ = run(chaos=chaos)
    assert state["status"] == "approved"
    statuses = [(e.attempt, e.status) for e in worker_events(tracer, 1) if e.status != "start"]
    assert statuses == [(1, "timeout"), (2, "ok")]


def test_worker_that_always_hangs_becomes_failed_section(run):
    chaos = Chaos((_f("hang", "worker", 1),))
    state, tracer, _ = run(chaos=chaos)
    assert [e.status for e in worker_events(tracer, 1, 0)].count("timeout") == 3
    assert state["sections"][1]["status"] == "failed"
    assert "NodeTimeoutError" in state["sections"][1]["error"]
