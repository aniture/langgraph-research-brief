# research-brief

A LangGraph multi-agent pipeline that turns a topic into a research brief, built to
fail gracefully. A **planner** splits the topic into 3–5 sub-questions, **workers** answer
them in parallel (`Send` fan-out), and a **judge** scores the draft against a rubric and
sends back only the weak sections (at most 2 revision rounds).

Everything runs offline with a deterministic fake LLM; real Claude calls go through the
same interface. A `--chaos` flag injects deterministic faults so every recovery path can
be watched in the terminal and is covered by a test.

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q                                   # 32 tests, ~7s, offline

python -m research_brief "solid-state batteries" --fake         # happy path
python -m research_brief "solid-state batteries" --fake --chaos # every worker fault at once
python -m research_brief "topic" --fake --chaos judge_down      # judge fallback
python -m research_brief "topic" --fake --chaos planner_down    # clean stop (exit 2)

export ANTHROPIC_API_KEY=...                                    # or `ant auth login`
python -m research_brief "solid-state batteries"                # real Claude (claude-opus-5-5)
python -m research_brief "..." --model claude-sonnet-5-5        # cheaper model
```

### Crash and resume

Every run is checkpointed to SQLite (`--db`, default `research_brief.db`) under a
`--thread-id`. If the process dies, resume it:

```bash
python -m research_brief "topic" --fake --chaos crash_once --thread-id t1   # exits 137 mid fan-out
python -m research_brief --fake --resume --thread-id t1                     # finishes; only the dead worker re-runs
```

## Architecture

```mermaid
flowchart LR
    S([START]) --> P[planner]
    P -- "Send x N (3-5)" --> W[worker]
    W --> J[judge]
    J -- "Send weak sections only<br/>(revision < 2)" --> W
    J -- "all pass, or 2 revisions used" --> F[finalize] --> E([END])

    P -. "retries exhausted" .-> PH[planner_failed handler] -. "status=planner_failed" .-> E
    W -. "retries exhausted" .-> WH[worker_failed handler] -. "failed Section" .-> J
    J -. "retries exhausted /<br/>unparseable" .-> JH[judge_failed handler]
    JH -. "deterministic rubric,<br/>same route()" .-> W
    JH -.-> F

    subgraph every node attempt
      direction TB
      R["RetryPolicy (3 attempts, exp. backoff)<br/>retry_on: TransientLLMError | NodeTimeoutError"]
      T["timeout per attempt (async nodes)"]
    end
```

Dotted edges are LangGraph ≥1.2 node-level `error_handler`s. They run only after the
node's `RetryPolicy` is exhausted, and they turn the exception into state.

### Files

| Path | Role |
|---|---|
| `research_brief/state.py` | `BriefState`; `sections` merged by index so parallel workers write safely and revisions replace drafts |
| `research_brief/graph.py` | graph wiring, `Settings` (retries/timeouts), `run_pipeline()` with SQLite checkpointer |
| `research_brief/nodes/` | `planner`, `worker`, `judge` + `finalize`, and `handlers` (error handlers) |
| `research_brief/rubric.py` | deterministic checks: missing / failed / malformed / too short / no sources |
| `research_brief/llm.py` | `LLM` protocol, `FakeLLM`, `ClaudeLLM` (langchain-anthropic) |
| `research_brief/chaos.py` | deterministic fault plans keyed on (agent, index, revision, attempt) |
| `research_brief/trace.py` | one shared `Tracer` per run: live event lines + summary table |
| `research_brief/cli.py` | `python -m research_brief` |

## Failure modes

| Failure | Injected by | Detection | Recovery | End state | Test |
|---|---|---|---|---|---|
| Transient worker error (429/5xx/conn) | `--chaos` → worker 0, attempt 1 | `TransientLLMError` | `RetryPolicy` retries with backoff | section `ok`; trace: `retried after error` | `test_transient_retry.py` |
| Hung worker | `--chaos` → worker 1, attempt 1 | per-attempt `timeout` → `NodeTimeoutError` | retried like a transient error | section `ok`; trace: `retried after timeout` | `test_worker_timeout.py` |
| Persistent worker failure | `--chaos` → worker 2, every attempt | retries exhausted | `worker_failed` handler writes a `failed` Section and routes to the judge; siblings unaffected; judge re-sends it each round | `approved_with_gaps`, brief marks the GAP | `test_persistent_failure.py` |
| Malformed worker output (no exception) | `--chaos` → worker 3, first draft | worker can't parse → `malformed` Section (not retried); rubric flags it even if the LLM judge scores it high | judge re-sends it with feedback | section `ok` after revision 1 | `test_malformed_output.py` |
| Missing section | (defensive) | rubric: index in plan but not in `sections` | treated as weak → re-sent | — | `test_missing_section_is_flagged` |
| Non-retryable bug in a node (`KeyError`, 4xx) | test stub | not matched by `retry_on` | goes straight to the error handler (no wasted retries) | `failed` Section | `test_non_retryable_exception_is_not_retried` |
| Model refusal | real Claude only | `stop_reason == "refusal"` after server-side fallbacks | `RefusalError`, not retried → handler | `failed` Section | `test_claude_adapter.py` |
| Planner outage / bad plan | `--chaos planner_down` / stub | retries exhausted, or `PlannerError` (≠3–5 questions; not retried) | `planner_failed` handler → `END` | `status=planner_failed`, exit code 2, no workers run | `test_planner_failure.py` |
| Judge outage / unparseable verdict | `--chaos judge_down` / stub | retries exhausted, or `JudgeOutputError` | `judge_failed` handler runs the deterministic rubric and uses the **same** `route()` as the judge | `review.judged_by="fallback"`; loop still works | `test_judge_failure.py` |
| Revision never converges | stub | weak after round 2 | loop capped (`MAX_REVISIONS=2`) | `approved_with_gaps` | `test_revision_loop.py` |
| Process crash | `--chaos crash_once` (`os._exit(137)`) | — | SQLite checkpoint (`durability="sync"`); `--resume` re-runs only unfinished tasks | `approved` | `test_resume.py` (subprocess) |

## Design notes

- **Retries are explicit.** LangGraph's default `retry_on` never retries `RuntimeError`,
  `ValueError` or `OSError`. Here only `TransientLLMError` and `NodeTimeoutError` retry;
  everything else goes straight to the handler. The Anthropic SDK's own retries are off
  (`max_retries=0`), so there's one retry layer and the trace counts are true.
- **Failure is data.** Workers never raise for bad *output*; handlers turn exhausted
  *errors* into `failed` Sections. The judge only reads state, and siblings never notice.
- **Handlers must route explicitly.** A handler's output does not follow the failed node's
  outgoing edges. So `worker_failed` does `goto="judge"` (otherwise a round in which every
  worker fails would end the run without being judged), and the judge and its fallback
  both return `Command`s built by one shared `route()`. Covered by
  `test_judge_runs_once_per_round_even_when_every_worker_fails`.
- **The LLM judge can't overrule the rubric.** A section is weak if the LLM *or* the
  deterministic checks flag it.
- **Deterministic chaos.** Faults match on (agent, index, revision, attempt) and never use
  randomness. `crash_once` creates its marker with `O_EXCL` before dying, so it fires
  exactly once across processes and the resumed run doesn't crash again.
- **One tracer per run.** `run_pipeline()` creates it and passes it through LangGraph's
  runtime `context`, so every node shares it. Events are appended under a lock and
  written as whole lines; the summary is grouped per task, so concurrent workers stay
  readable (`test_trace_concurrency.py`).
- **Timeouts need async nodes** (LangGraph cancels the coroutine), which is why the graph
  is async and uses `AsyncSqliteSaver`.

## Known limitations

- `durability="sync"` is passed only when a checkpointer is present: in langgraph 1.2.25,
  passing it without one raises `AttributeError`.
- Each judge round re-scores every section, not only the revised ones. That's simpler and
  catches regressions, but costs more tokens with a real LLM.
- The real-Claude path is unit-tested with a stubbed client; there is no live API test in the suite.
