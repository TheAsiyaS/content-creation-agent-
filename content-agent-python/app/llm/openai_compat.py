"""
llm/openai_compat.py - adapter for any OpenAI-compatible Chat Completions API
(OpenAI, Groq, OpenRouter, Ollama, vLLM...). Set OPENAI_BASE_URL to switch host.

Exists mainly to prove the provider really is swappable: same interface as
gemini.py, different SDK underneath.
"""
from __future__ import annotations

import json

from openai import OpenAI

from .base import Reply, Tool, ToolCall, ToolResult, with_retries


class OpenAIChat:
    def __init__(self, client: OpenAI, model: str, system: str, tools: list[Tool], temperature: float):
        self.client, self.model, self.temperature = client, model, temperature
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self.tools = [{"type": "function",
                       "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                      for t in tools]

    def _call(self) -> Reply:
        kwargs = {"model": self.model, "messages": self.messages, "temperature": self.temperature}
        if self.tools:
            kwargs["tools"] = self.tools
        msg = with_retries(lambda: self.client.chat.completions.create(**kwargs)).choices[0].message
        self.messages.append(msg.model_dump(exclude_none=True))
        calls = [ToolCall(id=tc.id, name=tc.function.name, args=json.loads(tc.function.arguments or "{}"))
                 for tc in (msg.tool_calls or [])]
        return Reply(text=msg.content or "", tool_calls=calls)

    def send(self, text: str) -> Reply:
        self.messages.append({"role": "user", "content": text})
        return self._call()

    def send_tool_results(self, results: list[ToolResult]) -> Reply:
        for r in results:
            self.messages.append({"role": "tool", "tool_call_id": r.call.id,
                                  "content": json.dumps(r.output, default=str)[:8000]})
        return self._call()


class OpenAICompatLLM:
    name = "openai"

    def __init__(self, api_key: str, model: str, base_url: str = ""):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        self.client = OpenAI(api_key=api_key, base_url=base_url or None)
        self.model = model

    def generate(self, system: str, prompt: str, temperature: float = 0.7) -> str:
        resp = with_retries(lambda: self.client.chat.completions.create(
            model=self.model, temperature=temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}]))
        return resp.choices[0].message.content or ""

    def start_chat(self, system: str, tools: list[Tool], temperature: float = 0.4) -> OpenAIChat:
        return OpenAIChat(self.client, self.model, system, tools, temperature)
