"""Claude adapter (Anthropic Python SDK).

- Structured output via `output_config.format` (JSON schema derived from the
  Pydantic model with `anthropic.transform_schema`), validated with Pydantic.
- Manual tool-use loop so every tool call is captured for the audit trail.
- Adaptive thinking is always on for Opus 5.5; depth is controlled with `effort`.
- Server-side refusal fallback is enabled (beta) so a safety decline on one
  model is retried on another inside the same call.
"""

from __future__ import annotations

import base64
import time
from typing import Optional

import anthropic
from pydantic import ValidationError

from .base import LLMConfigError, LLMError, LLMResult, T, Tool, ToolCall

MAX_TOOL_TURNS = 8
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _config_hint(exc: "anthropic.APIStatusError") -> str:
    """Turn a non-retryable API rejection into an actionable message."""
    msg = str(exc.message)
    if "credit balance" in msg.lower():
        hint = "The API key works but the Anthropic account has no credits - add credits under Plans & Billing at console.anthropic.com."
    elif exc.status_code in (401, 403):
        hint = "Check ANTHROPIC_API_KEY (invalid key or no access)."
    elif exc.status_code == 404:
        hint = "Check CLAUDE_MODEL (unknown model id)."
    else:
        hint = "Check ANTHROPIC_API_KEY and CLAUDE_MODEL."
    return f"Claude rejected the request ({exc.status_code}): {msg}. {hint}"


class ClaudeClient:
    provider = "claude"

    def __init__(self, model: str = "claude-opus-5-5", client: Optional[anthropic.Anthropic] = None):
        self.model = model
        self._client = client or anthropic.Anthropic()

    def structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        tools: Optional[list[Tool]] = None,
        effort: str = "medium",
        pdf_bytes: Optional[bytes] = None,
    ) -> LLMResult[T]:
        tools = tools or []
        tool_map = {t.name: t for t in tools}
        content: list[dict] = []
        if pdf_bytes:
            content.append(
                {
                    "type": "document",
                    "source": {"type": "base64", "media_type": "application/pdf", "data": base64.b64encode(pdf_bytes).decode()},
                }
            )
        content.append({"type": "text", "text": prompt})
        messages: list[dict] = [{"role": "user", "content": content}]

        params: dict = {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": anthropic.transform_schema(schema.model_json_schema())}},
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema, "strict": True} for t in tools
            ]

        result_calls: list[ToolCall] = []
        in_tok = out_tok = 0
        request_ids: list[str] = []
        started = time.monotonic()

        for _ in range(MAX_TOOL_TURNS):
            try:
                response = self._client.beta.messages.create(messages=messages, **params)
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError, anthropic.BadRequestError) as exc:
                raise LLMConfigError(_config_hint(exc)) from exc
            except TypeError as exc:  # raised by the SDK when no credentials can be resolved
                if "authentication" in str(exc).lower():
                    raise LLMConfigError("No Anthropic credentials found. Set ANTHROPIC_API_KEY (or use --llm offline).") from exc
                raise
            except anthropic.APIStatusError as exc:  # 429 / 5xx after SDK retries
                raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
            except anthropic.APIConnectionError as exc:
                raise LLMError(f"Claude API unreachable: {exc}") from exc

            request_ids.append(getattr(response, "_request_id", None) or "")
            in_tok += response.usage.input_tokens or 0
            out_tok += response.usage.output_tokens or 0

            if response.stop_reason == "refusal":
                category = getattr(response.stop_details, "category", None) if response.stop_details else None
                raise LLMError(f"Claude declined the request (category={category})")
            if response.stop_reason == "max_tokens":
                raise LLMError("Claude response hit max_tokens before finishing")

            if response.stop_reason in ("tool_use", "pause_turn"):
                messages.append({"role": "assistant", "content": response.content})
                if response.stop_reason == "pause_turn":
                    continue
                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    tool = tool_map.get(block.name)
                    output = tool.run(dict(block.input)) if tool else f'{{"error": "unknown tool {block.name}"}}'
                    result_calls.append(ToolCall(block.name, dict(block.input), output))
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": output, "is_error": tool is None})
                messages.append({"role": "user", "content": results})
                continue

            text = "".join(b.text for b in response.content if b.type == "text")
            try:
                parsed = schema.model_validate_json(text)
            except ValidationError as exc:
                raise LLMError(f"Claude output failed schema validation: {exc.error_count()} errors") from exc
            return LLMResult(
                output=parsed,
                provider=self.provider,
                model=response.model,
                tool_calls=result_calls,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=int((time.monotonic() - started) * 1000),
                request_ids=request_ids,
            )

        raise LLMError(f"Claude did not finish within {MAX_TOOL_TURNS} tool turns")
