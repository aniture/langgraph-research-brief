from conftest import worker_events

from research_brief.chaos import Chaos, _f


def test_persistent_worker_failure_becomes_state_and_siblings_finish(run):
    state, tracer, _ = run(chaos=Chaos((_f("persistent", "worker", 2),)))
    # no exception escaped; run finished with an explicit gap
    assert state["status"] == "approved_with_gaps"
    assert state["sections"][2]["status"] == "failed"
    assert "TransientLLMError" in state["sections"][2]["error"]
    assert all(state["sections"][i]["status"] == "ok" for i in (0, 1, 3))
    # retried 3x per round, re-dispatched on each of the 2 revisions, then given up
    for rev in (0, 1, 2):
        evs = worker_events(tracer, 2, rev)
        assert [e.status for e in evs].count("error") == 3
        assert evs[-1].status == "failed"
    assert state["revision"] == 2
    assert state["review"]["weak"] == [2]
    assert "GAP" in state["brief"] and state["brief"].count("GAP") == 1


def test_only_failed_section_is_resent(run):
    state, tracer, _ = run(chaos=Chaos((_f("persistent", "worker", 2),)))
    resent = {e.key for e in tracer.events if e.agent == "worker" and not e.key.endswith("/r0")}
    assert resent == {"q2/r1", "q2/r2"}


def test_judge_runs_once_per_round_even_when_every_worker_fails(run):
    """Regression: a handler's output skips the worker->judge edge, so it routes explicitly."""
    state, tracer, llm = run(chaos=Chaos((_f("persistent", "worker"),)))  # all indices
    assert state["status"] == "approved_with_gaps"
    assert state["review"]["weak"] == [0, 1, 2, 3]
    judge_starts = [e.key for e in tracer.events if e.agent == "judge" and e.status == "start"]
    assert judge_starts == ["r0", "r1", "r2"]                       # once per round, never doubled
