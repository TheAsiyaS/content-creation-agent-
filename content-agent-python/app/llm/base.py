"""
llm/base.py - the provider-neutral interface every LLM adapter implements.

This is the "swappable provider" part. The rest of the app only talks to
these classes, never to the Gemini or OpenAI SDK directly. To add a new
provider (Claude, Groq, a local model), write one new adapter file; nothing
else changes. This is the Adapter pattern.

Two ways to call a model:
  1. llm.generate(system, prompt)  -> plain text (judge, writer)
  2. llm.start_chat(system, tools) -> a ChatSession for tool calling (research agent)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

log = logging.getLogger(__name__)


@dataclass
class Tool:
    """A Python function the model is allowed to call.

    parameters is a JSON Schema describing the arguments. The model never runs
    code itself: it *asks* us to call `fn` with some args, we run it, and send
    the result back. That request/response loop is what "tool use" means.
    """
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]
    max_calls: int = 3  # per run; protects cost and stops loops


@dataclass
class ToolCall:
    id: str | None
    name: str
    args: dict


@dataclass
class Reply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class ToolResult:
    call: ToolCall
    output: Any


class ChatSession(Protocol):
    def send(self, text: str) -> Reply: ...
    def send_tool_results(self, results: list[ToolResult]) -> Reply: ...


class LLM(Protocol):
    name: str
    def generate(self, system: str, prompt: str, temperature: float = 0.7) -> str: ...
    def start_chat(self, system: str, tools: list[Tool], temperature: float = 0.4) -> ChatSession: ...


def with_retries(fn: Callable[[], Any], attempts: int = 3, base_delay: float = 2.0) -> Any:
    """Retry transient failures (rate limits, 5xx) with exponential backoff:
    wait 2s, then 4s. After the last attempt the error is raised."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if i == attempts - 1:
                raise
            delay = base_delay * (2 ** i)
            log.warning("LLM call failed (%s), retrying in %.0fs", exc, delay)
            time.sleep(delay)
