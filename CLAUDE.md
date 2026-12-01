# research-brief

LangGraph multi-agent pipeline: planner -> parallel workers (`Send`) -> judge -> approve or re-send weak sections (max 2 loops). Built to fail gracefully; `README.md` has the architecture diagram and failure-mode table.

## Commands

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[dev]"   # setup
.venv/bin/python -m pytest -q                                  # 32 tests, ~7s, fully offline
.venv/bin/python -m research_brief "topic" --fake --chaos      # demo: all worker faults at once
.venv/bin/python -m research_brief "topic"                     # real Claude (needs ANTHROPIC_API_KEY)
.venv/bin/python -m research_brief --fake --resume --thread-id ID   # resume a crashed run
```

Chaos scenarios: `workers` (default for bare `--chaos`), `planner_down`, `judge_down`, `crash_once`.

## Pinned versions

langgraph 1.2.25 (error handlers need >=1.2), langgraph-checkpoint-sqlite 3.1.3, langchain-anthropic 1.7.13. Python 3.12.

## Layout

- `research_brief/graph.py` wiring, `Settings`, `run_pipeline()` (creates the one shared `Tracer`, opens the SQLite checkpointer)
- `research_brief/nodes/` planner, worker, judge (+ `finalize`), `handlers.py` (error handlers)
- `research_brief/{state,rubric,chaos,trace,llm,errors,context,cli}.py`
- `tests/` one file per failure mode; `conftest.py` has a `run` fixture and `FAST` settings (tiny backoff/timeouts)

## Rules that are easy to break

- **Error handlers don't follow the failed node's edges.** A handler must route itself with `Command(goto=...)`. `worker_failed` goes to `judge`; `judge_failed` reuses `judge.route()` so both route identically. Without this, a round where every worker fails ends unjudged.
- **Only `TransientLLMError` and `NodeTimeoutError` retry** (`errors.is_retryable`). LangGraph's default `retry_on` never retries RuntimeError/ValueError/OSError. Bad worker *output* is not an exception: it becomes a `malformed` Section; the judge sends it back.
- **One retry layer.** `ClaudeLLM` sets `max_retries=0` so the Anthropic SDK doesn't multiply LangGraph's retries.
- **Nodes must be async** (node timeouts cancel the coroutine) and use `AsyncSqliteSaver`.
- **`durability="sync"` only with a checkpointer**: langgraph 1.2.25 raises AttributeError otherwise.
- **`sections` is keyed by int index** with a merge reducer; keys must stay ints through SQLite round-trips (tested).
- **Tracer is one shared object** passed via runtime `context` (`Ctx`), never created per node. Events are whole records under a lock.
- **Chaos is deterministic**: faults match (agent, index, revision, attempt); no randomness. `crash_once` uses an `O_EXCL` marker file so it fires once across processes.
- The judge ANDs LLM scores with deterministic rubric checks; an LLM can't pass a malformed section.

## Status

All steps built and passing. The real-Claude path (default `claude-opus-5-5`, effort `medium`, server-side refusal fallbacks) is only tested against a stubbed client: **no live API call has been made.** Known limitations: judge re-scores every section each round; README mermaid diagram not rendered/verified.

Likely next steps: a live smoke test with a real key, tuning `Settings` timeouts for real latency, scoring only revised sections.
