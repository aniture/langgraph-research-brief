"""Crash mid-run, then resume from the SQLite checkpoint.

A real crash needs a real process, so the pipeline runs in a subprocess and the
`crash_once` fault calls os._exit(137) partway through the worker fan-out. The fault
creates its marker file with O_EXCL before dying, so it fires exactly once: the
resumed process sees the marker and runs normally.
"""

import json
import os
import subprocess
import sys

from research_brief.chaos import CRASH_EXIT_CODE


def cli(*args, cwd):
    return subprocess.run([sys.executable, "-m", "research_brief", *args],
                          capture_output=True, text=True, cwd=cwd, timeout=60)


def test_crashed_run_resumes_and_only_reruns_unfinished_work(tmp_path):
    db, marker = str(tmp_path / "run.db"), str(tmp_path / "crash.marker")
    common = ["--fake", "--db", db, "--thread-id", "t1", "--chaos", "crash_once", "--marker", marker]

    first = cli("sodium-ion batteries", *common, "--quiet", cwd=tmp_path)
    assert first.returncode == CRASH_EXIT_CODE, first.stderr
    assert os.path.exists(marker)
    assert "status:" not in first.stderr        # died before finishing

    second = cli(*common, "--resume", "--json", cwd=tmp_path)
    assert second.returncode == 0, second.stderr
    out = json.loads(second.stdout)
    state, events = out["state"], out["events"]

    assert state["status"] == "approved"
    assert sorted(int(k) for k in state["sections"]) == [0, 1, 2, 3]
    # Only the crashed worker ran again; planner and finished siblings came from the checkpoint.
    started = [(e["agent"], e["key"]) for e in events if e["status"] == "start"]
    assert ("planner", "plan") not in started
    assert [k for a, k in started if a == "worker"] == ["q2/r0"]
    assert events[0]["agent"] == "runner" and events[0]["status"] == "resume"


def test_resume_of_finished_run_is_a_noop(tmp_path):
    db = str(tmp_path / "run.db")
    assert cli("topic", "--fake", "--db", db, "--thread-id", "t2", "--quiet", cwd=tmp_path).returncode == 0
    again = cli("--fake", "--db", db, "--thread-id", "t2", "--resume", "--json", cwd=tmp_path)
    out = json.loads(again.stdout)
    assert out["state"]["status"] == "approved"
    assert [e["status"] for e in out["events"]] == ["resume"]


def test_section_keys_stay_ints_through_sqlite_checkpoints(tmp_path, run):
    """If the serializer turned 2 into '2', the merge reducer would keep both drafts."""
    from research_brief import FakeLLM

    state, _, _ = run(llm=FakeLLM(thin_first_draft=frozenset({1})), db_path=str(tmp_path / "k.db"))
    assert state["revision"] == 1
    assert list(state["sections"]) == [0, 1, 2, 3] or sorted(state["sections"]) == [0, 1, 2, 3]
    assert all(isinstance(k, int) for k in state["sections"])
