"""Provider-neutral LLM interface.

Agents only ever call `LLMClient.structured(...)`: give it a system prompt, a
user prompt, a Pydantic schema and (optionally) tools, and get back a validated
instance of the schema. Each provider adapter owns its own tool-use loop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Optional, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when a provider can't produce a valid structured answer for one
    call (outage, rate limit, refusal, bad JSON). Agents catch this and fall
    back to deterministic logic."""


class LLMConfigError(RuntimeError):
    """Misconfiguration (missing/invalid credentials, unknown model, malformed
    request). Deliberately NOT an LLMError: silently falling back would make a
    broken setup look healthy, so this aborts the run with a clear message."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict  # JSON schema with additionalProperties: false
    fn: Callable[..., Any]

    def run(self, args: dict) -> str:
        try:
            result = self.fn(**args)
        except Exception as exc:  # tool errors are reported back to the model, not raised
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        return result if isinstance(result, str) else json.dumps(result, default=str)


@dataclass
class ToolCall:
    name: str
    input: dict
    output: str


@dataclass
class LLMResult(Generic[T]):
    output: T
    provider: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    request_ids: list[str] = field(default_factory=list)

    def trace(self) -> dict:
        """Compact, JSON-safe summary for the audit log."""
        return {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "tool_calls": [{"name": c.name, "input": c.input, "output": c.output[:500]} for c in self.tool_calls],
            "request_ids": self.request_ids,
        }


class LLMClient(Protocol):
    provider: str
    model: str

    def structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        tools: Optional[list[Tool]] = None,
        effort: str = "medium",
        pdf_bytes: Optional[bytes] = None,
    ) -> LLMResult[T]: ...
