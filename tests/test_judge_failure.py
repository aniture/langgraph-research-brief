from research_brief import FakeLLM, scenario
from research_brief.chaos import Chaos, _f


def test_judge_outage_falls_back_to_deterministic_checks(run):
    state, tracer, _ = run(chaos=scenario("judge_down"))
    assert state["status"] == "approved"
    assert state["review"]["judged_by"] == "fallback"
    judge = [e for e in tracer.events if e.agent == "judge"]
    assert [e.status for e in judge].count("error") == 3 and judge[-1].status == "fallback"


def test_fallback_still_catches_bad_sections_and_drives_revision(run):
    chaos = Chaos((_f("persistent", "judge"), _f("malformed", "worker", 3, revisions={0})))
    state, tracer, _ = run(chaos=chaos)
    first = next(e for e in tracer.events if e.agent == "judge" and e.status == "fallback")
    assert "[3]" in first.detail
    assert state["revision"] == 1 and state["status"] == "approved"
    assert state["review"]["judged_by"] == "fallback"


def test_unparseable_judge_output_falls_back_without_retrying(run):
    class GarbageJudge(FakeLLM):
        async def complete(self, role, system, user, meta):
            if role == "judge":
                return "I think it's all great!"
            return await super().complete(role, system, user, meta)

    state, tracer, _ = run(llm=GarbageJudge())
    assert state["review"]["judged_by"] == "fallback" and state["status"] == "approved"
    assert max(e.attempt for e in tracer.events if e.agent == "judge") == 1
