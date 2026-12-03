"""工具执行：写入记忆，并把结果回传给模型（不再终止对话）。"""
import asyncio

from packages.chat import stream as stream_module
from packages.chat.stream import ChatStreamService
from packages.chat.tools import parse_tool_args


def _service() -> ChatStreamService:
    return ChatStreamService(llm=object(), system_prompt="")


def test_parse_tool_args():
    assert parse_tool_args('{"text": "x"}') == {"text": "x"}
    assert parse_tool_args("not json") == {}
    assert parse_tool_args("[]") == {}


def test_run_tools_saves_and_returns_messages(monkeypatch):
    calls = []

    async def fake_remember(session_id, text, kind="fact"):
        calls.append((session_id, text, kind))
        return 1

    monkeypatch.setattr(stream_module, "remember", fake_remember)

    ai_message, tool_messages = asyncio.run(_service()._run_tools(
        "s1",
        {0: {
            "id": "call_1",
            "name": "remember",
            "args": '{"text": "喜欢猫", "kind": "preference"}',
        }},
    ))

    assert calls == [("s1", "喜欢猫", "preference")]
    assert ai_message.tool_calls[0]["id"] == "call_1"
    assert tool_messages[0].content.startswith("已写入长期记忆")
    assert tool_messages[0].tool_call_id == "call_1"


def test_run_tools_failure_message(monkeypatch):
    async def fake_remember(session_id, text, kind="fact"):
        return 0

    monkeypatch.setattr(stream_module, "remember", fake_remember)
    _ai, tool_messages = asyncio.run(_service()._run_tools(
        "s2", {0: {"id": "c1", "name": "remember", "args": '{"text": "喜欢猫"}'}}
    ))

    assert tool_messages[0].content == "记忆写入失败。"


def test_run_tools_missing_text():
    _ai, tool_messages = asyncio.run(_service()._run_tools(
        "s3", {0: {"id": "c1", "name": "remember", "args": "not-json"}}
    ))

    assert tool_messages[0].content == "参数缺失，没有写入记忆。"


def test_run_tools_unknown_tool():
    _ai, tool_messages = asyncio.run(_service()._run_tools(
        "s4", {0: {"id": "c1", "name": "search", "args": '{"q": "x"}'}}
    ))

    assert tool_messages[0].content == "未知工具 search，没有执行。"
