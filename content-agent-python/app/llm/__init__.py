"""Pick the LLM adapter from settings. The only place that knows provider names."""
from __future__ import annotations

from ..config import Settings
from .base import LLM, Reply, Tool, ToolCall, ToolResult  # noqa: F401  (re-export)


def get_llm(settings: Settings) -> LLM:
    provider = settings.llm_provider.lower()
    if provider == "gemini":
        from .gemini import GeminiLLM
        return GeminiLLM(settings.gemini_api_key, settings.gemini_model)
    if provider in ("openai", "openai_compat"):
        from .openai_compat import OpenAICompatLLM
        return OpenAICompatLLM(settings.openai_api_key, settings.openai_model, settings.openai_base_url)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r} (use 'gemini' or 'openai')")
