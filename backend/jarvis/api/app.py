from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from jarvis.config import get_settings
from jarvis.core.diagnostics import render_diagnostics, run_diagnostics
from jarvis.core.llm import LLMClient
from jarvis.core.logging_setup import setup_logging
from jarvis.core.memory import MemoryService
from jarvis.core.orchestrator import Orchestrator
from jarvis.db.repositories import Repositories, set_repositories
from jarvis.tools.files import build_file_tools
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.system_info import build_system_tools
from jarvis.tools.web import build_web_tools


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None


class ApprovalDecision(BaseModel):
    approved: bool


class MemoryCreate(BaseModel):
    content: str


def build_default_registry(settings) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in [
        *build_file_tools(settings.workspace_root, settings),
        *build_web_tools(tavily_api_key=settings.tavily_api_key),
        *build_system_tools(),
    ]:
        registry.register(tool)
    return registry


class JarvisRuntime:
    def __init__(self):
        self.settings = get_settings()
        setup_logging(self.settings.log_level)
        self.repos = Repositories()
        set_repositories(self.repos)
        self.registry = build_default_registry(self.settings)
        self.llm = LLMClient(self.settings)
        self.memory = MemoryService(self.repos.memories, self.llm, self.settings)
        self.orchestrator = Orchestrator(
            self.settings, self.registry, self.repos, self.llm, self.memory
        )


_runtime: JarvisRuntime | None = None


def get_runtime() -> JarvisRuntime:
    global _runtime
    if _runtime is None:
        _runtime = JarvisRuntime()
    return _runtime


def create_app() -> FastAPI:
    app = FastAPI(title=get_settings().assistant_name, version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/chat")
    async def chat(request: ChatRequest) -> dict[str, Any]:
        runtime = get_runtime()
        result = await runtime.orchestrator.handle(request.message, request.conversation_id)
        return {
            "conversation_id": result.conversation_id,
            "reply": result.reply,
            "status": result.status,
            "request_type": result.request_type,
            "task_id": result.task_id,
            "approval_id": result.approval_id,
            "tool_trace": result.tool_trace,
        }

    @app.post("/api/approvals/{approval_id}/decide")
    async def decide_approval(approval_id: str, decision: ApprovalDecision) -> dict[str, Any]:
        runtime = get_runtime()
        result = await runtime.orchestrator.decide_and_resume(approval_id, decision.approved)
        return {
            "conversation_id": result.conversation_id,
            "reply": result.reply,
            "status": result.status,
            "tool_trace": result.tool_trace,
        }

    @app.get("/api/approvals")
    async def pending_approvals() -> list[dict]:
        runtime = get_runtime()
        return runtime.repos.approvals.list_pending()

    @app.get("/api/tasks")
    async def tasks(limit: int = 50) -> list[dict]:
        return get_runtime().repos.tasks.list_tasks(limit)

    @app.get("/api/tasks/{task_id}")
    async def task_detail(task_id: str) -> dict:
        task = get_runtime().repos.tasks.get(task_id)
        if task is None:
            raise HTTPException(404, "Task not found")
        return task

    @app.get("/api/conversations")
    async def conversations(limit: int = 20) -> list[dict]:
        return get_runtime().repos.conversations.list_recent(limit)

    @app.get("/api/conversations/{conversation_id}/messages")
    async def conversation_messages(conversation_id: str) -> list[dict]:
        return get_runtime().repos.messages.history(conversation_id, 500)

    @app.post("/api/memory")
    async def remember(request: MemoryCreate) -> dict:
        runtime = get_runtime()
        try:
            memory_id = runtime.memory.remember(request.content)
        except Exception as exc:
            raise HTTPException(400, str(exc))
        await runtime.memory.embed_and_attach(memory_id, request.content)
        return {"id": memory_id}

    @app.get("/api/memory")
    async def recall(q: str = "", limit: int = 10) -> list[dict]:
        runtime = get_runtime()
        if q:
            return runtime.memory.recall(q, limit=limit)
        return runtime.repos.memories.recent(limit)

    @app.delete("/api/memory/{memory_id}")
    async def forget(memory_id: int) -> dict:
        ok = get_runtime().repos.memories.forget(memory_id)
        if not ok:
            raise HTTPException(404, "Memory not found or already deleted")
        return {"forgotten": memory_id}

    @app.get("/api/audit")
    async def audit_tail(limit: int = 50) -> list[dict]:
        return get_runtime().repos.audit.tail(limit)

    @app.get("/api/diagnostics")
    async def diagnostics() -> dict:
        runtime = get_runtime()
        results = await run_diagnostics(runtime.registry)
        return {"report": render_diagnostics(results), "checks": [r.__dict__ for r in results]}

    return app


app = create_app()
