from research_brief import FakeLLM


def test_happy_path_approves_all_sections(run):
    state, tracer, llm = run()
    assert state["status"] == "approved"
    assert len(state["questions"]) == 4
    assert sorted(state["sections"]) == [0, 1, 2, 3]
    assert all(s["status"] == "ok" for s in state["sections"].values())
    assert state["review"]["weak"] == [] and state["review"]["judged_by"] == "llm"
    assert state["revision"] == 0
    assert "GAP" not in state["brief"]
    assert [r for r, _ in llm.calls].count("worker") == 4


def test_planner_bounds_are_enforced_for_three_and_five(run):
    for n in (3, 5):
        state, _, _ = run(llm=FakeLLM(n_questions=n))
        assert state["status"] == "approved" and len(state["sections"]) == n
