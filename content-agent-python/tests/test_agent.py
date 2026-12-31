from app.agent import run_agent
from app.llm.base import Reply, Tool, ToolCall
from app.llm.fake import FakeLLM

calls = []
ECHO = Tool(name="echo", description="", parameters={}, max_calls=1,
            fn=lambda q: calls.append(q) or {"url": f"https://ex.com/{q}"})


def test_agent_runs_tool_then_answers_and_records_urls():
    llm = FakeLLM(chat_replies=[Reply(tool_calls=[ToolCall("1", "echo", {"q": "a"})]), Reply(text="final")])
    r = run_agent(llm, "sys", "task", [ECHO])
    assert r.report == "final" and r.steps == 1
    assert "https://ex.com/a" in r.seen_urls


def test_per_tool_limit_is_enforced_in_code():
    calls.clear()
    llm = FakeLLM(chat_replies=[Reply(tool_calls=[ToolCall("1", "echo", {"q": "a"})]),
                                Reply(tool_calls=[ToolCall("2", "echo", {"q": "b"})]),
                                Reply(text="done")])
    r = run_agent(llm, "sys", "task", [ECHO])
    assert calls == ["a"]                      # second call was refused
    assert r.tool_log[1]["ok"] is False


def test_step_budget_stops_infinite_tool_loop():
    loop = [Reply(tool_calls=[ToolCall(str(i), "nope", {})]) for i in range(10)] + [Reply(text="stopped")]
    llm = FakeLLM(chat_replies=loop)
    r = run_agent(llm, "sys", "task", [ECHO], max_steps=3)
    assert r.steps == 4          # 3 real steps + 1 "budget used up" answer
    assert r.report == ""        # model asked for tools again; we stop anyway


def test_tool_exception_is_returned_to_model_not_raised():
    boom = Tool(name="boom", description="", parameters={}, fn=lambda: 1 / 0)
    llm = FakeLLM(chat_replies=[Reply(tool_calls=[ToolCall("1", "boom", {})]), Reply(text="ok")])
    r = run_agent(llm, "sys", "task", [boom])
    assert r.report == "ok" and r.tool_log[0]["ok"] is False
