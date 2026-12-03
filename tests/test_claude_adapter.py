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
