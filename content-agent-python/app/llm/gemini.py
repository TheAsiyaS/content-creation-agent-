"""
llm/gemini.py - Google Gemini adapter (default provider), using the
official `google-genai` SDK.

We turn OFF the SDK's automatic function calling and run the loop ourselves
(in agent.py). More code, but you control the budget, can log every step,
and can explain exactly what happens in an interview.
"""
from __future__ import annotations

from google import genai
from google.genai import types

from .base import Reply, Tool, ToolCall, ToolResult, with_retries


class GeminiChat:
    def __init__(self, client: genai.Client, model: str, config: types.GenerateContentConfig):
        self.client, self.model, self.config = client, model, config
        self.history: list[types.Content] = []   # the whole conversation, in Gemini's format

    def _call(self) -> Reply:
        resp = with_retries(lambda: self.client.models.generate_content(
            model=self.model, contents=self.history, config=self.config))
        content = resp.candidates[0].content if resp.candidates else None
        if content is None:
            return Reply(text="")
        # Keep the model's turn exactly as returned (it can carry hidden
        # "thought signatures" that Gemini needs on the next call).
        self.history.append(content)
        parts = content.parts or []
        # Skip "thought" parts (internal reasoning) and keep only the visible answer.
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        calls = [ToolCall(id=p.function_call.id, name=p.function_call.name, args=dict(p.function_call.args or {}))
                 for p in parts if getattr(p, "function_call", None)]
        return Reply(text=text, tool_calls=calls)

    def send(self, text: str) -> Reply:
        self.history.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))
        return self._call()

    def send_tool_results(self, results: list[ToolResult]) -> Reply:
        parts = [types.Part.from_function_response(name=r.call.name, id=r.call.id,
                                                   response={"result": r.output}) for r in results]
        self.history.append(types.Content(role="user", parts=parts))
        return self._call()


class GeminiLLM:
    name = "gemini"

    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, system: str, prompt: str, temperature: float = 0.7) -> str:
        cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
        resp = with_retries(lambda: self.client.models.generate_content(
            model=self.model, contents=prompt, config=cfg))
        return resp.text or ""

    def start_chat(self, system: str, tools: list[Tool], temperature: float = 0.4) -> GeminiChat:
        decls = [types.FunctionDeclaration(name=t.name, description=t.description,
                                           parameters_json_schema=t.parameters) for t in tools]
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            tools=[types.Tool(function_declarations=decls)] if decls else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        return GeminiChat(self.client, self.model, cfg)
