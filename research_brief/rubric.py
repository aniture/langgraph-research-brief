"""Deterministic quality checks.

These run on every judge pass (the LLM can't wave through a malformed section) and
are the whole review when the judge LLM is down.
"""

from __future__ import annotations

from .state import Review, Section, SectionReview

MIN_WORDS = 40
PASS_SCORE = 6

RUBRIC_TEXT = f"""Score each section 0-10:
- directly answers its sub-question (0-4)
- specific, evidence-based claims rather than generic filler (0-3)
- cites at least one source (0-2)
- at least {MIN_WORDS} words, no padding (0-1)
A section scoring below {PASS_SCORE} must be revised; give one sentence of actionable feedback."""


def check_section(section: Section | None) -> list[str]:
    if section is None:
        return ["missing: no worker output recorded"]
    if section["status"] == "failed":
        return [f"failed: {section.get('error') or 'worker error'}"]
    if section["status"] == "malformed":
        return [f"malformed: {section.get('error') or 'unparseable output'}"]
    issues = []
    if len(section["answer"].split()) < MIN_WORDS:
        issues.append(f"too short (<{MIN_WORDS} words)")
    if not section["sources"]:
        issues.append("no sources cited")
    return issues


def deterministic_review(questions: list[str], sections: dict[int, Section]) -> Review:
    reviews: list[SectionReview] = []
    for i in range(len(questions)):
        issues = check_section(sections.get(i))
        reviews.append(SectionReview(index=i, score=PASS_SCORE + 2 if not issues else 2, issues=issues,
                                     feedback="; ".join(issues)))
    return Review(judged_by="fallback", sections=reviews, weak=[r["index"] for r in reviews if r["issues"]])
