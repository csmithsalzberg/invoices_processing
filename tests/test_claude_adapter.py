"""ClaudeClient against a stubbed Anthropic SDK client (no network)."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from invoice_agent.llm.base import LLMError, Tool
from invoice_agent.llm.claude import ClaudeClient
from invoice_agent.models import RiskAssessment


def msg(stop_reason, content, stop_details=None):
    return NS(stop_reason=stop_reason, content=content, usage=NS(input_tokens=10, output_tokens=5), model="claude-opus-5-5", stop_details=stop_details, _request_id="req_1")


class StubMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def client_with(*responses):
    stub = StubMessages(responses)
    return ClaudeClient(client=NS(beta=NS(messages=stub))), stub


def test_tool_loop_then_structured_output():
    tool_use = NS(type="tool_use", id="tu_1", name="lookup", input={"item": "WidgetA"})
    final = NS(type="text", text='{"risk_level": "low", "signals": [], "rationale": "fine"}')
    llm, stub = client_with(msg("tool_use", [tool_use]), msg("end_turn", [final]))
    tool = Tool("lookup", "x", {"type": "object", "properties": {"item": {"type": "string"}}, "required": ["item"], "additionalProperties": False}, lambda item: {"stock": 15})

    res = llm.structured(system="s", prompt="p", schema=RiskAssessment, tools=[tool])

    assert res.output.risk_level == "low"
    assert res.tool_calls[0].output == '{"stock": 15}'
    second = stub.requests[1]["messages"]
    assert second[-1]["content"][0]["tool_use_id"] == "tu_1"
    req = stub.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["fallbacks"] == "default"
    assert req["output_config"]["format"]["type"] == "json_schema" and req["tools"][0]["strict"] is True
    assert res.input_tokens == 20


def test_refusal_raises_llm_error():
    llm, _ = client_with(msg("refusal", [], stop_details=NS(category="cyber")))
    with pytest.raises(LLMError, match="declined"):
        llm.structured(system="s", prompt="p", schema=RiskAssessment)


def test_invalid_json_raises_llm_error():
    llm, _ = client_with(msg("end_turn", [NS(type="text", text='{"risk_level": "extreme"}')]))
    with pytest.raises(LLMError, match="schema"):
        llm.structured(system="s", prompt="p", schema=RiskAssessment)


def test_auth_failure_is_a_config_error_not_a_silent_fallback():
    import anthropic
    import httpx

    from invoice_agent.llm.base import LLMConfigError

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.AuthenticationError("invalid x-api-key", response=httpx.Response(401, request=req), body=None)

    class Raising:
        def create(self, **kw):
            raise err

    llm = ClaudeClient(client=NS(beta=NS(messages=Raising())))
    with pytest.raises(LLMConfigError, match="ANTHROPIC_API_KEY"):
        llm.structured(system="s", prompt="p", schema=RiskAssessment)


def test_rate_limit_is_a_recoverable_llm_error():
    import anthropic
    import httpx

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)

    class Raising:
        def create(self, **kw):
            raise err

    llm = ClaudeClient(client=NS(beta=NS(messages=Raising())))
    with pytest.raises(LLMError, match="429"):
        llm.structured(system="s", prompt="p", schema=RiskAssessment)


def test_no_credits_gives_a_billing_hint():
    import anthropic
    import httpx

    from invoice_agent.llm.base import LLMConfigError

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.BadRequestError("Your credit balance is too low to access the Anthropic API.", response=httpx.Response(400, request=req), body=None)

    class Raising:
        def create(self, **kw):
            raise err

    llm = ClaudeClient(client=NS(beta=NS(messages=Raising())))
    with pytest.raises(LLMConfigError, match="no credits"):
        llm.structured(system="s", prompt="p", schema=RiskAssessment)


def test_grok_surfaces_xai_error_body():
    """xAI returns the reason as a bare string body; it must reach the user."""
    import httpx
    import openai

    from invoice_agent.llm.base import LLMConfigError
    from invoice_agent.llm.grok import GrokClient

    req = httpx.Request("POST", "https://api.x.ai/v1/chat/completions")
    err = openai.BadRequestError("Error code: 400", response=httpx.Response(400, request=req), body="Incorrect API key provided.")

    class Raising:
        def create(self, **kw):
            raise err

    llm = GrokClient.__new__(GrokClient)
    llm.model = "grok-4.7"
    llm._client = NS(chat=NS(completions=Raising()))
    with pytest.raises(LLMConfigError, match="Incorrect API key"):
        llm.structured(system="s", prompt="p", schema=RiskAssessment)
