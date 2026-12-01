"""Exception taxonomy.

Retrying is an explicit decision: only `TransientLLMError` and LangGraph's
`NodeTimeoutError` are retried. (LangGraph's default predicate silently refuses to
retry RuntimeError/ValueError/OSError, which makes "what retries?" an accident.)
"""

from __future__ import annotations

from langgraph.errors import NodeTimeoutError


class TransientLLMError(Exception):
    """Rate limit, 5xx, connection reset: worth retrying."""


class RefusalError(Exception):
    """Model declined (stop_reason=refusal) even after server-side fallbacks. Not retried."""


class PlannerError(Exception):
    """Planner produced an unusable plan (not retried: the same prompt gives the same junk)."""


class JudgeOutputError(Exception):
    """Judge LLM returned something we cannot parse."""


def is_retryable(exc: Exception) -> bool:
    return isinstance(exc, (TransientLLMError, NodeTimeoutError))
