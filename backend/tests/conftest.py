from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from jarvis.api.app import JarvisRuntime  # noqa: E402


class _FunctionCall:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments


class _ToolCall:
    def __init__(self, call_id: str, function: _FunctionCall):
        self.id = call_id
        self.type = "function"
        self.function = function

    def model_dump(self, exclude_none: bool = False):
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.function.name, "arguments": self.function.arguments},
        }


class _Message:
    def __init__(self, content: str | None = None, tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none: bool = False):
        data = {"role": "assistant", "content": self.content}
        if not exclude_none or self.content is not None:
            if self.content is None:
                data.pop("content")
        if self.tool_calls:
            data["tool_calls"] = [call.model_dump() for call in self.tool_calls]
        return data


class _Choice:
    def __init__(self, message: _Message):
        self.message = message


class _Response:
    def __init__(self, message: _Message):
        self.choices = [_Choice(message)]


class ScriptedLLM:
    """Deterministic LLM double: yields queued responses, records every request."""

    def __init__(self):
        self.script: list[_Message] = []
        self.requests: list[dict] = []

    def queue(self, *messages: _Message) -> None:
        self.script.extend(messages)

    async def chat(self, messages, tools=None, temperature: float = 0.4):
        self.requests.append({"messages": messages, "tools": tools})
        if not self.script:
            raise AssertionError("ScriptedLLM ran dry - add more queued responses")
        return _Response(self.script.pop(0))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_DB_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("JARVIS_WORKSPACE_ROOT", str(tmp_path / "workspace"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-key-0000000000000000")
    monkeypatch.setenv("JARVIS_SEMANTIC_MEMORY", "false")

    from jarvis.config import reset_settings
    from jarvis.db import repositories as repo_module

    reset_settings()
    repo_module._db = None
    repo_module._repos = None

    runtime = JarvisRuntime()
    yield runtime

    repo_module._db = None
    repo_module._repos = None
    reset_settings()


@pytest.fixture()
def llm(env):
    scripted = ScriptedLLM()
    env.llm = scripted
    env.orchestrator.llm = scripted
    return scripted


@pytest.fixture()
def workspace(env):
    return env.settings.workspace_root
