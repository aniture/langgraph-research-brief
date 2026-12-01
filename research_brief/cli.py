"""Command line entrypoint.

    python -m research_brief "topic" --fake --chaos
    python -m research_brief "topic"                       # real Claude (ANTHROPIC_API_KEY)
    python -m research_brief --resume --thread-id ID       # continue a crashed run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid

from .chaos import scenario
from .graph import Settings, run_pipeline
from .llm import DEFAULT_CLAUDE_MODEL, ClaudeLLM, FakeLLM
from .trace import Tracer

EXIT = {"approved": 0, "approved_with_gaps": 0, "planner_failed": 2}


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="research_brief", description="Multi-agent research brief")
    p.add_argument("topic", nargs="?")
    p.add_argument("--fake", action="store_true", help="offline deterministic LLM")
    p.add_argument("--model", default=DEFAULT_CLAUDE_MODEL)
    p.add_argument("--chaos", nargs="?", const="workers", default="none", metavar="SCENARIO",
                   help="fault plan: workers (default), planner_down, judge_down, crash_once")
    p.add_argument("--marker", help="marker file for crash_once (default: <db>.crashed)")
    p.add_argument("--db", default="research_brief.db", help="SQLite checkpoint file")
    p.add_argument("--thread-id", help="run id (default: random); reuse with --resume")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--timeout", type=float, help="worker timeout seconds (default: 2 fake / 90 real)")
    p.add_argument("--quiet", action="store_true", help="no live event lines")
    p.add_argument("--json", action="store_true", help="print final state + events as JSON on stdout")
    args = p.parse_args(argv)
    if not args.resume and not args.topic:
        p.error("topic is required unless --resume")
    if args.resume and not args.thread_id:
        p.error("--resume needs --thread-id")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    thread_id = args.thread_id or uuid.uuid4().hex[:8]
    llm = FakeLLM() if args.fake else ClaudeLLM(model=args.model)
    chaos = scenario(args.chaos, marker_path=args.marker or f"{args.db}.crashed")
    timeout = args.timeout or (2.0 if args.fake else 90.0)
    settings = Settings(worker_timeout=timeout, llm_timeout=max(timeout, 2.0) if args.fake else 120.0,
                        retry_interval=0.05 if args.fake else 0.5)
    tracer = Tracer(live=not args.quiet and not args.json)

    print(f"thread_id={thread_id} db={args.db} chaos={args.chaos}", file=sys.stderr)
    state, tracer = asyncio.run(run_pipeline(
        args.topic, llm=llm, chaos=chaos, tracer=tracer, settings=settings,
        db_path=args.db, thread_id=thread_id, resume=args.resume))

    if args.json:
        json.dump({"state": state, "events": [e.__dict__ for e in tracer.events]}, sys.stdout, default=str)
        print()
    else:
        print("\n" + tracer.summary() + "\n", file=sys.stderr)
        if state.get("brief"):
            print(state["brief"])
        print(f"status: {state.get('status')}" + (f" ({state['error']})" if state.get("error") else ""),
              file=sys.stderr)
    return EXIT.get(state.get("status", ""), 1)


if __name__ == "__main__":
    sys.exit(main())
