from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jarvis.config import get_settings
from jarvis.db.database import Database

_db: Database | None = None


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def get_db() -> Database:
    global _db
    if _db is None:
        settings = get_settings()
        path = settings.sqlite_path
        if path is None:
            raise RuntimeError("SQLite path missing from settings")
        _db = Database(Path(path))
    return _db


def set_db(db: Database) -> None:
    global _db
    _db = db


class ConversationRepository:
    def __init__(self, db: Database):
        self.db = db

    def create(self, title: str = "") -> str:
        cid = new_id("conv")
        now = utcnow_iso()
        self.db.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (cid, title, now, now),
        )
        return cid

    def exists(self, conversation_id: str) -> bool:
        return self.db.query_one("SELECT id FROM conversations WHERE id = ?", (conversation_id,)) is not None

    def touch(self, conversation_id: str) -> None:
        self.db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (utcnow_iso(), conversation_id))

    def set_title_if_empty(self, conversation_id: str, title: str) -> None:
        row = self.db.query_one("SELECT title FROM conversations WHERE id = ?", (conversation_id,))
        if row is not None and not row["title"]:
            self.db.execute("UPDATE conversations SET title = ? WHERE id = ?", (title[:80], conversation_id))

    def list_recent(self, limit: int = 20) -> list[dict]:
        rows = self.db.query_all(
            "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in rows]


class MessageRepository:
    def __init__(self, db: Database):
        self.db = db

    def add(self, conversation_id: str, role: str, content: str,
            tool_call_id: str | None = None, tool_name: str | None = None) -> int:
        cur = self.db.execute(
            "INSERT INTO messages (conversation_id, role, content, tool_call_id, tool_name, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (conversation_id, role, content, tool_call_id, tool_name, utcnow_iso()),
        )
        return int(cur.lastrowid)

    def history(self, conversation_id: str, limit: int) -> list[dict]:
        rows = self.db.query_all(
            "SELECT role, content, tool_call_id, tool_name FROM messages"
            " WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit),
        )
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "tool_call_id": r["tool_call_id"],
                "tool_name": r["tool_name"],
            }
            for r in reversed(rows)
        ]


class TaskRepository:
    def __init__(self, db: Database):
        self.db = db

    def create(self, goal: str, steps: list[str], conversation_id: str | None = None) -> str:
        task_id = new_id("task")
        now = utcnow_iso()
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO tasks (id, conversation_id, goal, status, created_at, updated_at)"
                " VALUES (?, ?, ?, 'RUNNING', ?, ?)",
                (task_id, conversation_id, goal, now, now),
            )
            for i, description in enumerate(steps, start=1):
                conn.execute(
                    "INSERT INTO task_steps (task_id, step_index, description, status, updated_at)"
                    " VALUES (?, ?, ?, 'PENDING', ?)",
                    (task_id, i, description, now),
                )
        return task_id

    def get(self, task_id: str) -> dict | None:
        row = self.db.query_one("SELECT * FROM tasks WHERE id = ?", (task_id,))
        if row is None:
            return None
        task = dict(row)
        task["steps"] = [
            dict(r)
            for r in self.db.query_all(
                "SELECT * FROM task_steps WHERE task_id = ? ORDER BY step_index", (task_id,)
            )
        ]
        return task

    def list_tasks(self, limit: int = 50) -> list[dict]:
        return [dict(r) for r in self.db.query_all(
            "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
        )]

    def update_status(self, task_id: str, status: str,
                      verification_status: str | None = None) -> None:
        if verification_status is not None:
            self.db.execute(
                "UPDATE tasks SET status = ?, verification_status = ?, updated_at = ? WHERE id = ?",
                (status, verification_status, utcnow_iso(), task_id),
            )
        else:
            self.db.execute(
                "UPDATE tasks SET status = ?, updated_at = ? WHERE id = ?",
                (status, utcnow_iso(), task_id),
            )

    def complete_next_step(self, task_id: str, result_summary: str, verified: bool) -> bool:
        row = self.db.query_one(
            "SELECT id FROM task_steps WHERE task_id = ? AND status = 'PENDING' ORDER BY step_index LIMIT 1",
            (task_id,),
        )
        if row is None:
            return False
        self.db.execute(
            "UPDATE task_steps SET status = 'COMPLETED', result_summary = ?, verified = ?, updated_at = ?"
            " WHERE id = ?",
            (result_summary[:500], 1 if verified else 0, utcnow_iso(), row["id"]),
        )
        self.db.execute(
            "UPDATE tasks SET current_step = current_step + 1, updated_at = ? WHERE id = ?",
            (utcnow_iso(), task_id),
        )
        return True

    def fail_step(self, task_id: str, result_summary: str) -> bool:
        row = self.db.query_one(
            "SELECT id FROM task_steps WHERE task_id = ? AND status = 'PENDING' ORDER BY step_index LIMIT 1",
            (task_id,),
        )
        if row is None:
            return False
        self.db.execute(
            "UPDATE task_steps SET status = 'FAILED', result_summary = ?, verified = 0, updated_at = ?"
            " WHERE id = ?",
            (result_summary[:500], utcnow_iso(), row["id"]),
        )
        return True

    def finalize_from_steps(self, task_id: str) -> tuple[str, str]:
        task = self.get(task_id)
        if task is None:
            return ("UNKNOWN", "task missing")
        steps = task["steps"]
        if not steps:
            final, verification = "COMPLETED", "UNVERIFIED"
        else:
            done = sum(1 for s in steps if s["status"] == "COMPLETED")
            failed = sum(1 for s in steps if s["status"] == "FAILED")
            all_verified = all(s["verified"] == 1 for s in steps)
            if done == len(steps) and failed == 0 and all_verified:
                final, verification = "COMPLETED", "VERIFIED"
            elif done > 0 or failed > 0:
                final, verification = "PARTIALLY_COMPLETED", "PARTIALLY_VERIFIED"
            else:
                final, verification = "FAILED", "FAILED"
        self.update_status(task_id, final, verification)
        return final, verification


class ApprovalRepository:
    def __init__(self, db: Database):
        self.db = db

    def create_pending(self, tool: str, arguments: dict, risk: str,
                       task_id: str | None = None, conversation_id: str | None = None) -> str:
        approval_id = new_id("appr")
        self.db.execute(
            "INSERT INTO approvals (id, task_id, conversation_id, tool, arguments_json, risk, status, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?)",
            (approval_id, task_id, conversation_id, tool, json.dumps(arguments), risk, utcnow_iso()),
        )
        return approval_id

    def get(self, approval_id: str) -> dict | None:
        row = self.db.query_one("SELECT * FROM approvals WHERE id = ?", (approval_id,))
        if row is None:
            return None
        record = dict(row)
        record["arguments"] = json.loads(record.pop("arguments_json"))
        return record

    def list_pending(self) -> list[dict]:
        records = []
        for r in self.db.query_all("SELECT * FROM approvals WHERE status = 'PENDING' ORDER BY created_at"):
            record = dict(r)
            record["arguments"] = json.loads(record.pop("arguments_json"))
            records.append(record)
        return records

    def decide(self, approval_id: str, approved: bool) -> dict | None:
        record = self.get(approval_id)
        if record is None or record["status"] != "PENDING":
            return None
        self.db.execute(
            "UPDATE approvals SET status = ?, decided_at = ? WHERE id = ?",
            ("APPROVED" if approved else "DENIED", utcnow_iso(), approval_id),
        )
        return self.get(approval_id)


class MemoryRepository:
    def __init__(self, db: Database):
        self.db = db

    def remember(self, content: str, kind: str = "LONG", source: str = "user") -> int:
        cur = self.db.execute(
            "INSERT INTO memories (kind, content, source, created_at) VALUES (?, ?, ?, ?)",
            (kind, content.strip(), source, utcnow_iso()),
        )
        return int(cur.lastrowid)

    def set_embedding(self, memory_id: int, embedding: bytes) -> None:
        self.db.execute("UPDATE memories SET embedding = ? WHERE id = ?", (embedding, memory_id))

    def forget(self, memory_id: int) -> bool:
        cur = self.db.execute("UPDATE memories SET active = 0 WHERE id = ? AND active = 1", (memory_id,))
        return cur.rowcount > 0

    def search(self, query: str, limit: int = 5) -> list[dict]:
        like = f"%{query}%"
        rows = self.db.query_all(
            "SELECT id, kind, content, source, embedding IS NOT NULL AS has_embedding, created_at"
            " FROM memories WHERE active = 1 AND content LIKE ? ORDER BY id DESC LIMIT ?",
            (like, limit),
        )
        return [dict(r) for r in rows]

    def list_active(self, with_embeddings: bool = True) -> list[dict]:
        sql = (
            "SELECT id, kind, content, source, embedding, created_at FROM memories"
            " WHERE active = 1 AND embedding IS NOT NULL"
            if with_embeddings
            else "SELECT id, kind, content, source, embedding, created_at FROM memories WHERE active = 1"
        )
        return [dict(r) for r in self.db.query_all(sql)]

    def recent(self, limit: int = 10) -> list[dict]:
        rows = self.db.query_all(
            "SELECT id, kind, content, source, created_at FROM memories"
            " WHERE active = 1 ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in rows]


class AuditRepository:
    def __init__(self, db: Database):
        self.db = db

    def insert(self, json_line: str) -> None:
        record = json.loads(json_line)
        self.db.execute(
            "INSERT INTO audit_log (ts, event, payload_json) VALUES (?, ?, ?)",
            (record.get("ts", utcnow_iso()), record.get("event", "unknown"), json_line),
        )

    def tail(self, limit: int = 50) -> list[dict]:
        rows = self.db.query_all(
            "SELECT ts, event, payload_json FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        )
        results = []
        for r in reversed(rows):
            payload = json.loads(r["payload_json"])
            payload["ts"] = r["ts"]
            results.append(payload)
        return results


class StateRepository:
    def __init__(self, db: Database):
        self.db = db

    def set(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO kv_state (key, value, updated_at) VALUES (?, ?, ?)"
            " ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
            (key, value, utcnow_iso()),
        )

    def get(self, key: str) -> str | None:
        row = self.db.query_one("SELECT value FROM kv_state WHERE key = ?", (key,))
        return row["value"] if row else None


class Repositories:
    def __init__(self, db: Database | None = None):
        self.db = db or get_db()
        self.conversations = ConversationRepository(self.db)
        self.messages = MessageRepository(self.db)
        self.tasks = TaskRepository(self.db)
        self.approvals = ApprovalRepository(self.db)
        self.memories = MemoryRepository(self.db)
        self.audit = AuditRepository(self.db)
        self.state = StateRepository(self.db)


_repos: Repositories | None = None


def get_repositories() -> Repositories:
    global _repos
    if _repos is None:
        _repos = Repositories()
    return _repos


def set_repositories(repos: Repositories) -> None:
    global _repos
    _repos = repos


def get_audit_repository() -> AuditRepository:
    return get_repositories().audit
