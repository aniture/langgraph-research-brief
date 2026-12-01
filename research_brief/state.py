"""Graph state.

`sections` is keyed by sub-question index and merged with `merge_sections`, so
parallel workers in the same superstep write disjoint keys safely, and a revised
section *replaces* its earlier draft instead of being appended next to it.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

SectionStatus = Literal["ok", "failed", "malformed"]
RunStatus = Literal["running", "approved", "approved_with_gaps", "planner_failed"]


class Section(TypedDict):
    index: int
    question: str
    status: SectionStatus
    answer: str
    sources: list[str]
    error: str | None
    revision: int


class SectionReview(TypedDict):
    index: int
    score: int
    issues: list[str]
    feedback: str


class Review(TypedDict):
    judged_by: Literal["llm", "fallback"]
    sections: list[SectionReview]
    weak: list[int]


def merge_sections(left: dict[int, Section] | None, right: dict[int, Section] | None) -> dict[int, Section]:
    """Last-write-wins per index; keys from different workers never collide."""
    return {**(left or {}), **(right or {})}


class BriefState(TypedDict, total=False):
    topic: str
    questions: list[str]
    sections: Annotated[dict[int, Section], merge_sections]
    revision: int
    review: Review
    status: RunStatus
    error: str | None
    brief: str


class WorkerInput(TypedDict):
    """Payload of each `Send("worker", ...)`; also what the worker's error handler receives."""

    topic: str
    index: int
    question: str
    revision: int
    feedback: str
