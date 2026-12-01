"""LLM interface with a deterministic fake and a real Claude implementation.

Every call is `complete(role, system, user, meta)`. The real client sends
`system`/`user`; the fake builds deterministic output from `meta` (structured
inputs), so it never has to parse prompt text and tests stay stable when prompts
are reworded.
"""

from __future__ import annotations

import json
from typing import Any, Literal, Protocol

from .errors import RefusalError, TransientLLMError

Role = Literal["planner", "worker", "judge"]

DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"


class LLM(Protocol):
    async def complete(self, role: Role, system: str, user: str, meta: dict[str, Any]) -> str: ...


class FakeLLM:
    """Offline, deterministic stand-in.

    thin_first_draft: section indices whose *first* draft is deliberately too short,
    so the judge has something legitimate to send back (exercises the revise loop).
    """

    def __init__(self, n_questions: int = 4, thin_first_draft: frozenset[int] = frozenset()):
        self.n_questions = n_questions
        self.thin_first_draft = thin_first_draft
        self.calls: list[tuple[Role, dict[str, Any]]] = []

    async def complete(self, role: Role, system: str, user: str, meta: dict[str, Any]) -> str:
        self.calls.append((role, meta))
        if role == "planner":
            topic = meta["topic"]
            angles = ["core definition and scope of", "current state of the art in",
                      "main risks and open problems in", "practical adoption of",
                      "likely future direction of"]
            return json.dumps({"questions": [f"What is the {a} {topic}?" for a in angles[: self.n_questions]]})
        if role == "worker":
            i, q = meta["index"], meta["question"]
            if i in self.thin_first_draft and meta["revision"] == 0:
                return json.dumps({"answer": "TBD.", "sources": []})
            body = (f"Answer to '{q}'. " + "This paragraph summarises the evidence, weighs competing "
                    "views, and notes the key uncertainty that a reader should track. " * 4).strip()
            return json.dumps({"answer": body, "sources": [f"https://example.org/source-{i}-{meta['revision']}"]})
        if role == "judge":
            out = []
            for s in meta["sections"]:
                good = s["status"] == "ok" and len(s["answer"].split()) >= 40 and s["sources"]
                out.append({"index": s["index"], "score": 8 if good else 3,
                            "feedback": "" if good else "Expand with evidence and cite sources."})
            return json.dumps({"sections": out})
        raise ValueError(f"unknown role {role}")


class ClaudeLLM:
    """Real Claude via langchain-anthropic.

    - SDK retries off (max_retries=0): LangGraph's RetryPolicy is the single retry layer,
      otherwise retries multiply (SDK x graph) and the trace under-reports them.
    - Server-side refusal fallbacks on ("default" routing): a safety decline on the primary
      model is re-run on a fallback model inside the same call.
    - Effort set explicitly: Opus 5.5 defaults to "medium"; JSON-shaped research answers
      don't need more, and it keeps latency well inside the worker timeout.
    """

    def __init__(self, model: str = DEFAULT_CLAUDE_MODEL, max_tokens: int = 16000, effort: str = "medium"):
        from langchain_anthropic import ChatAnthropic

        self.chat = ChatAnthropic(
            model=model, max_tokens=max_tokens, max_retries=0,
            betas=["server-side-fallback-2026-07-01"], model_kwargs={"fallbacks": "default"},
            output_config={"effort": effort},
        )

    async def complete(self, role: Role, system: str, user: str, meta: dict[str, Any]) -> str:
        import anthropic

        try:
            msg = await self.chat.ainvoke([("system", system), ("human", user)])
        # APITimeoutError subclasses APIConnectionError; Overloaded (529), ServiceUnavailable
        # and GatewayTimeout subclass InternalServerError. 4xx other than 408/429 are bugs: not retried.
        except (anthropic.APIConnectionError, anthropic.RateLimitError,
                anthropic.InternalServerError, anthropic.RequestTimeoutError) as e:
            raise TransientLLMError(f"{type(e).__name__}: {e}") from e
        if msg.response_metadata.get("stop_reason") == "refusal":
            raise RefusalError(f"{role}: model declined (after fallbacks)")
        return msg.text


def extract_json(raw: str) -> Any:
    """Parse JSON, tolerating a ```json fence (real models sometimes add one)."""
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        s = s.rsplit("```", 1)[0]
    return json.loads(s)
