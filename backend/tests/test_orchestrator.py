import asyncio

from conftest import ScriptedLLM, _Message, _ToolCall, _FunctionCall
from jarvis.tools.base import ToolContext


def _call(name: str, args: str) -> _ToolCall:
    return _ToolCall("call_1", _FunctionCall(name, args))


def test_info_request_no_tools(env, llm):
    llm.queue(_Message(content="Hello! I am JARVIS."))
    result = asyncio.run(env.orchestrator.handle("Hello Jarvis", None))
    assert result.status == "COMPLETED"
    assert result.request_type == "INFO"
    assert result.reply == "Hello! I am JARVIS."
    history = env.repos.messages.history(result.conversation_id, 10)
    assert history[0]["role"] == "user"
    assert history[-1]["role"] == "assistant"


def test_action_request_runs_tool_and_reports_verified(env, llm, workspace):
    write_args = '{"path": "reports/note.txt", "content": "data"}'
    llm.queue(
        _Message(tool_calls=[_call("fs_write", write_args)]),
        _Message(content="I created reports/note.txt and verified its contents."),
    )
    result = asyncio.run(env.orchestrator.handle("Create a file called note.txt in reports.", None))
    assert result.status == "COMPLETED"
    assert result.request_type == "ACTION"
    assert len(result.tool_trace) == 1
    trace = result.tool_trace[0]
    assert trace["tool"] == "fs_write" and trace["verified"] is True
    assert (workspace / "reports" / "note.txt").read_text(encoding="utf-8") == "data"
    audit_events = [row["event"] for row in env.repos.audit.tail(50)]
    assert "tool.result" in audit_events and "turn.end" in audit_events


def test_high_risk_tool_pauses_for_approval_then_resumes(env, llm, workspace):
    (workspace / "victim.txt").write_text("delete me", encoding="utf-8")
    delete_args = '{"path": "victim.txt"}'
    llm.queue(
        _Message(tool_calls=[_call("fs_delete", delete_args)]),
        _Message(content="The file victim.txt has been deleted and verified gone."),
    )
    paused = asyncio.run(env.orchestrator.handle("Delete victim.txt please.", None))
    assert paused.status == "WAITING_FOR_APPROVAL"
    assert paused.approval_id is not None
    pending = env.repos.approvals.list_pending()
    assert pending and pending[0]["tool"] == "fs_delete"

    resumed = asyncio.run(env.orchestrator.decide_and_resume(paused.approval_id, True))
    assert resumed.status == "COMPLETED"
    assert not (workspace / "victim.txt").exists()
    record = env.repos.approvals.get(paused.approval_id)
    assert record["status"] == "APPROVED"


def test_denied_approval_never_executes(env, llm, workspace):
    (workspace / "keepme.txt").write_text("precious", encoding="utf-8")
    llm.queue(_Message(tool_calls=[_call("fs_delete", '{"path": "keepme.txt"}')]))
    paused = asyncio.run(env.orchestrator.handle("Delete keepme.txt.", None))
    denied = asyncio.run(env.orchestrator.decide_and_resume(paused.approval_id, False))
    assert denied.status == "COMPLETED"
    assert (workspace / "keepme.txt").exists()
    assert env.repos.approvals.get(paused.approval_id)["status"] == "DENIED"


def test_multi_step_plan_tracked_and_partially_completed(env, llm, workspace):
    plan_args = (
        '{"goal": "Prepare project folder", '
        '"steps": ["Create the folder", "Write a readme inside it"]}'
    )
    mkdir_args = '{"path": "ProjectX"}'
    llm.queue(
        _Message(tool_calls=[_call("plan_create", plan_args)]),
        _Message(tool_calls=[_call("fs_mkdir", mkdir_args)]),
        _Message(content="Folder created; readme still pending."),
    )
    result = asyncio.run(env.orchestrator.handle("Make ProjectX with a readme.", None))
    assert result.task_id is not None
    task = env.repos.tasks.get(result.task_id)
    statuses = [s["status"] for s in task["steps"]]
    assert statuses.count("COMPLETED") >= 1
    assert task["status"] in {"PARTIALLY_COMPLETED", "RUNNING"}
    assert result.request_type == "MULTI_STEP"


def test_consecutive_failures_trip_circuit_breaker(env, llm):
    llm.queue(*[
        _Message(tool_calls=[_call("fs_read", '{"path": "missing.txt"}')])
        for _ in range(3)
    ])
    result = asyncio.run(env.orchestrator.handle("Read missing.txt", None))
    assert result.status == "FAILED"
    assert "failed" in result.reply.lower()


def test_malformed_json_arguments_handled(env, llm):
    llm.queue(
        _Message(tool_calls=[_call("fs_write", "{not valid json")]),
        _Message(content="The file operation failed due to malformed arguments."),
    )
    result = asyncio.run(env.orchestrator.handle("write something", None))
    assert result.tool_trace[0]["status"] == "FAILED"
    assert result.status == "PARTIALLY_COMPLETED"


def test_empty_llm_reply_is_never_claimed_success(env, llm):
    llm.queue(_Message(content=None))
    result = asyncio.run(env.orchestrator.handle("hello", None))
    assert result.status == "UNKNOWN"
    assert "UNKNOWN" in result.reply
