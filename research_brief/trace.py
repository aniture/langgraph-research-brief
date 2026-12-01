"""Per-run trace recorder.

One `Tracer` is created by `run_pipeline()` before the graph starts and is handed to
every node through LangGraph's runtime context, so all workers share it; nothing
creates its own. Each event is one immutable record appended under a lock (sync
handlers may run in executor threads, not only on the event loop). Live output
writes each event as one complete line in a single `write()` call, and the summary
is grouped per agent/key, so concurrent workers never produce interleaved text.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import IO, AsyncIterator

def _next_revision_key(key: str) -> str | None:
    """'q3/r0' -> 'q3/r1' (worker task keys only)."""
    q, _, r = key.partition("/r")
    return f"{q}/r{int(r) + 1}" if r.isdigit() else None


# Terminal outcome per status, used for the summary's "status" column.
_TERMINAL = {"ok", "malformed", "failed", "fallback", "stopped", "approved", "approved_with_gaps"}


@dataclass(frozen=True)
class Event:
    seq: int
    t: float
    agent: str
    key: str
    attempt: int
    status: str
    detail: str = ""


class AttemptCounter:
    """Counts invocations per logical task so nodes know their attempt number.

    LangGraph retries by re-invoking the node, so the node itself counts; chaos
    keys faults on the same counter, which makes fault injection deterministic.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._n: dict[str, int] = defaultdict(int)

    def next(self, key: str) -> int:
        with self._lock:
            self._n[key] += 1
            return self._n[key]


class Tracer:
    def __init__(self, live: bool = False, stream: IO[str] | None = None) -> None:
        self.live = live
        self.stream = stream or sys.stderr
        self._lock = threading.Lock()
        self._events: list[Event] = []
        self._t0 = time.monotonic()

    @property
    def events(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def record(self, agent: str, key: str, status: str, detail: str = "", attempt: int = 0) -> Event:
        with self._lock:
            ev = Event(len(self._events), time.monotonic() - self._t0, agent, key, attempt, status, detail)
            self._events.append(ev)
            if self.live:
                self.stream.write(self.format_line(ev) + "\n")  # one write per event
                self.stream.flush()
        return ev

    @asynccontextmanager
    async def span(self, agent: str, key: str, attempt: int) -> AsyncIterator[None]:
        """Records start, then ok / error / timeout. Re-raises so LangGraph can retry."""
        self.record(agent, key, "start", attempt=attempt)
        try:
            yield
        except asyncio.CancelledError:
            # LangGraph enforces node timeouts by cancelling the coroutine.
            self.record(agent, key, "timeout", "cancelled (node timeout)", attempt)
            raise
        except Exception as e:
            self.record(agent, key, "error", f"{type(e).__name__}: {e}", attempt)
            raise

    @staticmethod
    def format_line(ev: Event) -> str:
        att = f"#{ev.attempt}" if ev.attempt else "  "
        detail = f"  {ev.detail}" if ev.detail else ""
        return f"[{ev.t:7.3f}s] {ev.agent:<8} {ev.key:<14} {att:<3} {ev.status:<10}{detail}"

    def summary(self) -> str:
        """Table: one row per agent/key, in first-seen order."""
        rows: dict[tuple[str, str], list[Event]] = {}
        for ev in self.events:
            rows.setdefault((ev.agent, ev.key), []).append(ev)
        header = f"{'agent':<8} {'task':<14} {'attempts':>8} {'retries':>7}  {'status':<18} recovery"
        lines = [header, "-" * len(header)]
        for (agent, key), evs in rows.items():
            attempts = max((e.attempt for e in evs), default=0)
            retries = max(attempts - 1, 0)
            terminal = [e for e in evs if e.status in _TERMINAL]
            status = terminal[-1].status if terminal else evs[-1].status
            causes = sorted({e.status for e in evs if e.status in ("error", "timeout")})
            recovery = [e.detail for e in evs if e.status in ("recovered", "fallback", "stopped", "failed")]
            rec = "; ".join(recovery) or (f"retried after {'/'.join(causes)}" if causes and status == "ok" else "")
            nxt = _next_revision_key(key) if agent == "worker" else None
            if nxt and (agent, nxt) in rows:
                rec = (rec + "; " if rec else "") + f"judge re-sent as {nxt}"
            rec = rec or "-"
            lines.append(f"{agent:<8} {key:<14} {attempts:>8} {retries:>7}  {status:<18} {rec}")
        return "\n".join(lines)
