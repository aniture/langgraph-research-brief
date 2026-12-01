"""ClaudeLLM error mapping, with ChatAnthropic stubbed (no network, no key needed)."""

import asyncio

import anthropic
import httpx2 as httpx
import pytest
from langchain_core.messages import AIMessage

from research_brief.errors import RefusalError, TransientLLMError, is_retryable
from research_brief.llm import ClaudeLLM


def _status_error(cls, code):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("x", response=httpx.Response(code, request=req), body=None)


class Stub:
    def __init__(self, result):
        self.result = result

    async def ainvoke(self, _):
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


@pytest.fixture
def llm(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    return ClaudeLLM()


def call(llm, result):
    llm.chat = Stub(result)
    return asyncio.run(llm.complete("worker", "s", "u", {}))


def test_request_payload_defaults(llm):
    p = llm.chat._get_request_payload([("human", "u")])
    assert p["model"] == "claude-opus-5-5" and p["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in p["betas"]
    assert p["output_config"] == {"effort": "medium"}
    assert "temperature" not in p and llm.chat.max_retries == 0


@pytest.mark.parametrize("exc", [
    _status_error(anthropic.RateLimitError, 429),
    _status_error(anthropic.OverloadedError, 529),
    _status_error(anthropic.InternalServerError, 500),
    anthropic.APITimeoutError(httpx.Request("POST", "https://x")),
    anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")),
])
def test_transient_errors_become_retryable(llm, exc):
    with pytest.raises(TransientLLMError) as ei:
        call(llm, exc)
    assert is_retryable(ei.value)


def test_client_errors_are_not_retried(llm):
    with pytest.raises(anthropic.BadRequestError) as ei:
        call(llm, _status_error(anthropic.BadRequestError, 400))
    assert not is_retryable(ei.value)


def test_refusal_is_a_non_retryable_error(llm):
    with pytest.raises(RefusalError) as ei:
        call(llm, AIMessage(content="", response_metadata={"stop_reason": "refusal"}))
    assert not is_retryable(ei.value)


def test_text_is_returned(llm):
    assert call(llm, AIMessage(content='{"answer": "a"}', response_metadata={"stop_reason": "end_turn"})) == '{"answer": "a"}'
