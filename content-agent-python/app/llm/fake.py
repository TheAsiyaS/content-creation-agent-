"""
llm/fake.py - a scripted LLM for tests and offline dry runs.

Tests must not call a real model: they would be slow, cost money, and give
different answers each time. FakeLLM returns answers you script in advance,
so tests are fast and deterministic.
"""
from __future__ import annotations

from typing import Callable

from .base import Reply, Tool, ToolResult


class FakeChat:
    def __init__(self, replies: list[Reply]):
        self.replies = list(replies)
        self.sent: list = []          # what the agent sent, so tests can inspect it

    def _next(self) -> Reply:
        return self.replies.pop(0) if self.replies else Reply(text="")

    def send(self, text: str) -> Reply:
        self.sent.append(text)
        return self._next()

    def send_tool_results(self, results: list[ToolResult]) -> Reply:
        self.sent.append(results)
        return self._next()


class FakeLLM:
    name = "fake"

    def __init__(self, generate_fn: Callable[[str, str], str] | None = None,
                 chat_replies: list[Reply] | None = None):
        self.generate_fn = generate_fn or (lambda system, prompt: "")
        self.chat_replies = chat_replies or []
        self.calls: list[tuple[str, str]] = []
        self.last_chat: FakeChat | None = None

    def generate(self, system: str, prompt: str, temperature: float = 0.7) -> str:
        self.calls.append((system, prompt))
        return self.generate_fn(system, prompt)

    def start_chat(self, system: str, tools: list[Tool], temperature: float = 0.4) -> FakeChat:
        self.last_chat = FakeChat(self.chat_replies)
        return self.last_chat
