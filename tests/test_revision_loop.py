from research_brief import FakeLLM


def test_weak_section_is_revised_once_then_approved(run):
    state, tracer, llm = run(llm=FakeLLM(thin_first_draft=frozenset({1})))
    assert state["status"] == "approved" and state["revision"] == 1
    worker_calls = [m for r, m in llm.calls if r == "worker"]
    assert len(worker_calls) == 5                                    # 4 drafts + 1 revision
    rev = [m for m in worker_calls if m["revision"] == 1]
    assert [m["index"] for m in rev] == [1] and "Expand" in rev[0]["feedback"]


def test_loop_is_capped_at_two_revisions(run):
    class NeverGood(FakeLLM):
        async def complete(self, role, system, user, meta):
            if role == "worker" and meta["index"] == 0:
                return '{"answer": "short", "sources": []}'
            return await super().complete(role, system, user, meta)

    state, tracer, llm = run(llm=NeverGood())
    assert state["revision"] == 2 and state["status"] == "approved_with_gaps"
    assert [r for r, _ in llm.calls].count("judge") == 3             # r0, r1, r2 then stop
    assert state["review"]["weak"] == [0]
