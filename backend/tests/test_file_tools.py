import asyncio

import pytest

from jarvis.tools.files import build_file_tools
from jarvis.tools.base import ToolContext


@pytest.fixture()
def tools(env):
    by_name = {tool.name: tool for tool in build_file_tools(env.settings.workspace_root)}
    return by_name


CTX = ToolContext()


def _run(coro):
    return asyncio.run(coro)


def test_write_then_verify_roundtrip(tools):
    report = _run(tools["fs_write"].execute({"path": "docs/a.txt", "content": "hello jarvis"}, CTX))
    assert report.ok, report.message_for_llm()
    assert report.verification.method == "content_hash_roundtrip"
    assert (tools["fs_write"].root / "docs" / "a.txt").read_text(encoding="utf-8") == "hello jarvis"


def test_read_returns_content_and_verifies_hash(tools):
    _run(tools["fs_write"].execute({"path": "b.txt", "content": "abc123"}, CTX))
    report = _run(tools["fs_read"].execute({"path": "b.txt"}, CTX))
    assert report.ok
    assert "abc123" in report.result.output
    assert report.verification.passed


def test_mkdir_and_list_verified(tools):
    _run(tools["fs_mkdir"].execute({"path": "proj/sub"}, CTX))
    listing = _run(tools["fs_list"].execute({"path": "."}, CTX))
    assert listing.ok
    assert "proj" in listing.result.output
    readback = _run(tools["fs_list"].verify({"path": "."}, listing))
    assert readback.passed


def test_delete_requires_high_risk_and_verifies_disappearance(tools):
    _run(tools["fs_write"].execute({"path": "victim.txt", "content": "x"}, CTX))
    report = _run(tools["fs_delete"].execute({"path": "victim.txt"}, CTX))
    assert report.status == "COMPLETED_VERIFIED"
    assert report.verification.detail == "path_gone=True"


def test_delete_nonempty_directory_refused(tools):
    _run(tools["fs_mkdir"].execute({"path": "full"}, CTX))
    _run(tools["fs_write"].execute({"path": "full/x.txt", "content": "x"}, CTX))
    report = _run(tools["fs_delete"].execute({"path": "full"}, CTX))
    assert report.status == "FAILED"


def test_path_traversal_blocked(tools):
    from jarvis.core.errors import ToolError

    with pytest.raises(ToolError) as outside:
        tools["fs_read"].resolve_in_sandbox("../../Windows/win.ini")
    assert "sandbox" in str(outside.value).lower()

    with pytest.raises(ToolError):
        tools["fs_read"].resolve_in_sandbox(str(tools["fs_write"].root.parent / "escape.txt"))


def test_missing_required_argument_rejected(tools):
    report = _run(tools["fs_write"].execute({"content": "no path"}, CTX))
    assert report.status == "FAILED"
    assert report.error.kind == "invalid_params"


def test_wrong_argument_type_rejected(tools):
    report = _run(tools["fs_write"].execute({"path": 123, "content": []}, CTX))
    assert report.status == "FAILED"
