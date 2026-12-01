"""Deterministic fault injection.

A fault plan is a fixed list of `Fault`s matched on (agent, index, revision, attempt),
never on randomness, so every `--chaos` run and every test behaves identically.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Literal

from .errors import TransientLLMError

FaultKind = Literal["transient", "hang", "persistent", "malformed", "crash_once"]
CRASH_EXIT_CODE = 137


@dataclass(frozen=True)
class Fault:
    kind: FaultKind
    agent: str
    index: int | None = None                 # None = any index (planner/judge have none)
    attempts: frozenset[int] | None = None   # None = every attempt
    revisions: frozenset[int] | None = None  # None = every revision

    def matches(self, agent: str, index: int | None, revision: int, attempt: int) -> bool:
        return (self.agent == agent
                and (self.index is None or self.index == index)
                and (self.attempts is None or attempt in self.attempts)
                and (self.revisions is None or revision in self.revisions))


@dataclass(frozen=True)
class Chaos:
    faults: tuple[Fault, ...] = ()
    marker_path: str | None = None  # required for crash_once
    crash_delay: float = 0.3        # let sibling workers finish & checkpoint before dying

    def _match(self, agent: str, index: int | None, revision: int, attempt: int) -> list[Fault]:
        return [f for f in self.faults if f.matches(agent, index, revision, attempt)]

    async def inject(self, agent: str, index: int | None, revision: int, attempt: int) -> None:
        """Called at the start of an agent attempt. May raise, hang, or kill the process."""
        for f in self._match(agent, index, revision, attempt):
            if f.kind in ("transient", "persistent"):
                raise TransientLLMError(f"chaos: injected {f.kind} error ({agent}[{index}] attempt {attempt})")
            if f.kind == "hang":
                await asyncio.Event().wait()  # never set: only the node timeout ends this
            if f.kind == "crash_once":
                await self._crash_once()

    def corrupt(self, agent: str, index: int | None, revision: int, attempt: int, raw: str) -> str:
        """Called on the LLM's raw output. Malformed faults return garbage without raising."""
        if any(f.kind == "malformed" for f in self._match(agent, index, revision, attempt)):
            return "<<garbled>> {answer: unterminated"
        return raw

    async def _crash_once(self) -> None:
        if not self.marker_path:
            raise RuntimeError("crash_once fault requires Chaos.marker_path")
        try:
            # O_EXCL create: succeeds exactly once across processes; the resumed run sees
            # the file and skips the crash. Written before dying so it is durable.
            fd = os.open(self.marker_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return
        os.write(fd, b"crashed\n")
        os.fsync(fd)
        os.close(fd)
        await asyncio.sleep(self.crash_delay)
        os._exit(CRASH_EXIT_CODE)  # hard kill: no cleanup, no finally blocks, like SIGKILL/OOM


def _f(kind: FaultKind, agent: str, index: int | None = None, attempts=None, revisions=None) -> Fault:
    return Fault(kind, agent, index,
                 frozenset(attempts) if attempts is not None else None,
                 frozenset(revisions) if revisions is not None else None)


def scenario(name: str, marker_path: str | None = None) -> Chaos:
    """Named fault plans used by the CLI (`--chaos NAME`) and tests."""
    plans: dict[str, tuple[Fault, ...]] = {
        "none": (),
        # The default --chaos: one of each worker fault, all in a single run.
        "workers": (
            _f("transient", "worker", 0, attempts={1}, revisions={0}),   # recovers on retry
            _f("hang", "worker", 1, attempts={1}, revisions={0}),        # timeout, recovers on retry
            _f("persistent", "worker", 2),                               # never recovers
            _f("malformed", "worker", 3, revisions={0}),                 # garbage, no exception
        ),
        "planner_down": (_f("persistent", "planner"),),
        "judge_down": (_f("persistent", "judge"),),
        "crash_once": (_f("crash_once", "worker", 2, revisions={0}),),
    }
    if name not in plans:
        raise ValueError(f"unknown chaos scenario {name!r}; choose from {sorted(plans)}")
    return Chaos(plans[name], marker_path=marker_path)
