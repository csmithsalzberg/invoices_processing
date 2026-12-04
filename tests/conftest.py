from __future__ import annotations

import dataclasses
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable, Optional, Union

import pytest

from invoice_agent import db
from invoice_agent.config import Settings
from invoice_agent.llm.base import LLMError, LLMResult, Tool, ToolCall

ROOT = Path(__file__).resolve().parent.parent
INVOICES = ROOT / "data" / "invoices"


@pytest.fixture(autouse=True)
def _hermetic_llm_env(monkeypatch):
    """Unit tests never call a real LLM, even when .env holds an API key."""
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "XAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "offline")


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = dataclasses.replace(
        Settings(),
        db_path=tmp_path / "test.db",
        runs_dir=tmp_path / "runs",
        log_path=tmp_path / "log.jsonl",
        llm_provider="offline",
    )
    db.init_db(s.db_path, reset=True)
    return s


Response = Union[object, Callable[..., object], Exception]


class FakeLLM:
    """Scripted LLM: queue responses per output schema.

    A response may be a model instance, an exception (e.g. LLMError), or a
    callable `(prompt, tools) -> instance` - which lets a test exercise tools.
    Every call is recorded in `.calls` for assertions.
    """

    provider = "fake"
    model = "fake-1"

    def __init__(self, script: Optional[dict[type, list[Response]]] = None):
        self.queues: dict[type, deque] = defaultdict(deque)
        for schema, responses in (script or {}).items():
            self.queues[schema].extend(responses)
        self.calls: list[dict] = []

    def structured(self, *, system, prompt, schema, tools=None, effort="medium", pdf_bytes=None):
        self.calls.append({"schema": schema.__name__, "prompt": prompt, "tools": [t.name for t in tools or []]})
        if not self.queues[schema]:
            raise LLMError(f"FakeLLM: no scripted response for {schema.__name__}")
        r = self.queues[schema].popleft()
        if isinstance(r, Exception):
            raise r
        tool_calls: list[ToolCall] = []
        if callable(r) and not isinstance(r, type):
            tool_map = {t.name: t for t in tools or []}

            def call_tool(name: str, **kwargs) -> str:
                out = tool_map[name].run(kwargs)
                tool_calls.append(ToolCall(name, kwargs, out))
                return out

            r = r(prompt, call_tool)
        return LLMResult(output=r, provider=self.provider, model=self.model, tool_calls=tool_calls, input_tokens=100, output_tokens=50)
