from conftest import worker_events

from research_brief.chaos import Chaos, _f


def test_malformed_output_does_not_raise_and_judge_sends_it_back(run):
    state, tracer, _ = run(chaos=Chaos((_f("malformed", "worker", 3, revisions={0}),)))
    first = worker_events(tracer, 3, 0)
    assert [e.status for e in first] == ["start", "malformed"]      # no error, no retry
    judge_r0 = next(e for e in tracer.events if e.agent == "judge" and e.key == "r0" and e.status == "ok")
    assert "[3]" in judge_r0.detail                                  # judge noticed
    assert state["sections"][3]["status"] == "ok" and state["sections"][3]["revision"] == 1
    assert state["status"] == "approved" and state["revision"] == 1


def test_judge_catches_malformed_even_if_llm_judge_scores_it_high(run):
    """Deterministic checks are ANDed with the LLM: a lenient judge can't pass garbage."""
    from research_brief import FakeLLM
    import json

    class LenientJudge(FakeLLM):
        async def complete(self, role, system, user, meta):
            if role == "judge":
                return json.dumps({"sections": [{"index": s["index"], "score": 10, "feedback": ""}
                                                for s in meta["sections"]]})
            return await super().complete(role, system, user, meta)

    state, _, _ = run(llm=LenientJudge(), chaos=Chaos((_f("malformed", "worker", 3),)))
    assert state["review"]["weak"] == [3]
    assert state["status"] == "approved_with_gaps"


def test_missing_section_is_flagged():
    from research_brief.nodes.judge import merge_reviews

    review = merge_reviews(["a", "b"], {}, {0: {"score": 9}, 1: {"score": 9}})
    assert review["weak"] == [0, 1]
    assert review["sections"][0]["issues"][0].startswith("missing")
