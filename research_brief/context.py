"""Runtime context shared by every node in one run (passed via `ainvoke(context=...)`).

It is not checkpointed: on resume the caller supplies a fresh one, which is right,
because an LLM client and a trace recorder belong to a process, not to a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .chaos import Chaos
from .llm import LLM
from .trace import AttemptCounter, Tracer


@dataclass
class Ctx:
    llm: LLM
    tracer: Tracer
    chaos: Chaos = field(default_factory=Chaos)
    attempts: AttemptCounter = field(default_factory=AttemptCounter)
