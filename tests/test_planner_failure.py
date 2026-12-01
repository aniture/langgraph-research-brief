from research_brief import FakeLLM, scenario


def test_planner_outage_stops_cleanly_after_retries(run):
    state, tracer, llm = run(chaos=scenario("planner_down"))
    assert state["status"] == "planner_failed"
    assert "TransientLLMError" in state["error"]
    assert "sections" not in state or not state["sections"]
    assert [r for r, _ in llm.calls].count("worker") == 0
    plan = [e for e in tracer.events if e.agent == "planner"]
    assert [e.status for e in plan].count("error") == 3 and plan[-1].status == "stopped"


def test_planner_bad_plan_is_not_retried_and_stops(run):
    class TwoQuestions(FakeLLM):
        async def complete(self, role, system, user, meta):
            if role == "planner":
                return '{"questions": ["only one?", "two?"]}'
            return await super().complete(role, system, user, meta)

    state, tracer, _ = run(llm=TwoQuestions())
    assert state["status"] == "planner_failed" and "PlannerError" in state["error"]
    assert max(e.attempt for e in tracer.events if e.agent == "planner") == 1
