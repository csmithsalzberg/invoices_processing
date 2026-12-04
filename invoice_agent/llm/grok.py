"""xAI Grok adapter via xAI's OpenAI-compatible endpoint (https://api.x.ai/v1).

The case brief names Grok as the preferred engine. This adapter is
interface-compatible with the Claude one but has not been exercised against
the live xAI API (no key was available during development) - treat it as a
starting point. Requires `pip install openai` and XAI_API_KEY.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from pydantic import ValidationError

from .base import LLMConfigError, LLMError, LLMResult, T, Tool, ToolCall

MAX_TOOL_TURNS = 8


def _error_detail(exc: Exception) -> str:
    """xAI puts the reason in the body (sometimes as a bare string), which the
    OpenAI SDK's str() drops - surface it so the user knows what to fix."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else body.get("error")
    status = getattr(exc, "status_code", None)
    text = str(body) if body else str(exc)
    return f"({status}) {text}" if status else text


class GrokClient:
    provider = "grok"

    def __init__(self, model: str = "grok-4.7"):
        try:
            from openai import OpenAI  # imported lazily: optional dependency
        except ImportError as exc:  # pragma: no cover
            raise LLMError("pip install openai to use the Grok provider") from exc
        self.model = model
        self._client = OpenAI(api_key=os.environ["XAI_API_KEY"], base_url="https://api.x.ai/v1")

    def structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        tools: Optional[list[Tool]] = None,
        effort: str = "medium",
        pdf_bytes: Optional[bytes] = None,  # not supported: callers always pass extracted text too
    ) -> LLMResult[T]:
        tool_map = {t.name: t for t in tools or []}
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        kwargs: dict = {
            "model": self.model,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            },
        }
        if tools:
            kwargs["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
                for t in tools
            ]
        calls: list[ToolCall] = []
        in_tok = out_tok = 0
        started = time.monotonic()
        for _ in range(MAX_TOOL_TURNS):
            try:
                resp = self._client.chat.completions.create(messages=messages, **kwargs)
            except Exception as exc:
                detail = _error_detail(exc)
                if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"):
                    raise LLMConfigError(f"xAI rejected the request: {detail}. Check XAI_API_KEY and GROK_MODEL.") from exc
                raise LLMError(f"Grok API error: {detail}") from exc
            if resp.usage:
                in_tok += resp.usage.prompt_tokens or 0
                out_tok += resp.usage.completion_tokens or 0
            msg = resp.choices[0].message
            if msg.tool_calls:
                messages.append(msg.model_dump(exclude_none=True))
                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    tool = tool_map.get(tc.function.name)
                    output = tool.run(args) if tool else f'{{"error": "unknown tool {tc.function.name}"}}'
                    calls.append(ToolCall(tc.function.name, args, output))
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": output})
                continue
            try:
                parsed = schema.model_validate_json(msg.content or "")
            except ValidationError as exc:
                raise LLMError(f"Grok output failed schema validation: {exc.error_count()} errors") from exc
            return LLMResult(parsed, self.provider, self.model, calls, in_tok, out_tok, int((time.monotonic() - started) * 1000))
        raise LLMError(f"Grok did not finish within {MAX_TOOL_TURNS} tool turns")
