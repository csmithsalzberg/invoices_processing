"""LLM provider selection."""

from __future__ import annotations

import os
from typing import Optional

from ..config import Settings
from .base import LLMClient, LLMConfigError, LLMError, LLMResult, Tool, ToolCall

__all__ = ["LLMClient", "LLMConfigError", "LLMError", "LLMResult", "Tool", "ToolCall", "build_llm"]


def build_llm(settings: Settings, provider: Optional[str] = None) -> Optional[LLMClient]:
    """Return an LLM client, or None for offline (deterministic) mode.

    provider: "claude" | "grok" | "offline" | "auto" (default from settings).
    "auto" uses Claude if ANTHROPIC_API_KEY is set, else Grok if XAI_API_KEY is
    set, else offline.
    """
    choice = (provider or settings.llm_provider).lower()
    if choice == "auto":
        if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
            choice = "claude"
        elif os.getenv("XAI_API_KEY"):
            choice = "grok"
        else:
            choice = "offline"
    if choice == "offline":
        return None
    if choice == "claude":
        from .claude import ClaudeClient

        return ClaudeClient(model=settings.claude_model)
    if choice == "grok":
        from .grok import GrokClient

        return GrokClient(model=settings.grok_model)
    raise ValueError(f"Unknown LLM provider: {choice}")
