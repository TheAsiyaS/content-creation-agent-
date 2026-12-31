"""
agent.py - the research agent: an LLM in a loop with tools.

This is the "agentic" core. The loop is:

    send task -> model replies
    while the model asks for tools:
        run each requested tool (enforcing per-tool limits)
        send results back -> model replies
        if over budget: answer with "stop, write the report" and exit
    return the model's final text

Guardrails, all in code:
  - max_steps: hard cap on loop iterations (cost + infinite-loop protection)
  - Tool.max_calls: e.g. arXiv may be called once
  - tool errors are returned to the model as data, not raised
  - every URL a tool returns is recorded, so we can later check whether the
    model's SOURCE_URL is real or invented
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from .llm.base import LLM, Tool, ToolResult

log = logging.getLogger(__name__)
URL_RE = re.compile(r"https?://[^\s\"'<>)]+")


@dataclass
class AgentResult:
    report: str
    steps: int
    tool_log: list[dict] = field(default_factory=list)   # what was called, with which args
    seen_urls: set[str] = field(default_factory=set)     # every URL the tools returned


def run_agent(llm: LLM, system: str, task: str, tools: list[Tool], max_steps: int = 5) -> AgentResult:
    by_name = {t.name: t for t in tools}
    used: dict[str, int] = {t.name: 0 for t in tools}
    result = AgentResult(report="", steps=0)

    chat = llm.start_chat(system, tools)
    reply = chat.send(task)

    while reply.tool_calls:
        result.steps += 1
        over_budget = result.steps > max_steps
        outputs = []
        for call in reply.tool_calls:
            tool = by_name.get(call.name)
            if over_budget:
                # Every tool call must get an answer, so we answer with a stop signal.
                output = {"error": "Tool budget used up. Write the final report now without tools."}
            elif tool is None:
                output = {"error": f"unknown tool {call.name}"}
            elif used[call.name] >= tool.max_calls:
                output = {"error": f"{call.name} call limit reached ({tool.max_calls}). Write the report now."}
            else:
                used[call.name] += 1
                try:
                    output = tool.fn(**call.args)
                except Exception as exc:  # noqa: BLE001 - report tool failures to the model honestly
                    output = {"error": f"{type(exc).__name__}: {exc}"}
            text = json.dumps(output, default=str)
            result.seen_urls.update(URL_RE.findall(text))
            result.tool_log.append({"tool": call.name, "args": call.args, "ok": "error" not in output})
            log.info("tool %s(%s) -> %s", call.name, call.args, "ok" if "error" not in output else output["error"])
            outputs.append(ToolResult(call=call, output=output))
        reply = chat.send_tool_results(outputs)
        if over_budget:
            break

    result.report = reply.text
    return result
