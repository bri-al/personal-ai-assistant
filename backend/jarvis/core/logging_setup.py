from __future__ import annotations

import json
import logging
import logging.handlers
import sys
from datetime import datetime, timezone
from pathlib import Path

from jarvis.core.security import redact_arguments

_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
_configured = False


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def setup_logging(level: str = "INFO") -> None:
    global _configured
    if _configured:
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("jarvis")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    file_handler = logging.handlers.RotatingFileHandler(
        _LOG_DIR / "jarvis.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(console)
    root.addHandler(file_handler)
    root.propagate = False
    _configured = True


class AuditLogger:
    def __init__(self) -> None:
        self._logger = logging.getLogger("jarvis.audit")
        if not self._logger.handlers:
            _LOG_DIR.mkdir(parents=True, exist_ok=True)
            handler = logging.handlers.RotatingFileHandler(
                _LOG_DIR / "audit.jsonl",
                maxBytes=5_000_000,
                backupCount=10,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False

    def log(self, event: str, *, task_id: str | None = None,
            conversation_id: str | None = None, tool: str | None = None,
            arguments: dict | None = None, outcome: str | None = None,
            verification: str | None = None, error: str | None = None,
            retries: int | None = None, status: str | None = None, **extra) -> None:
        record = {
            "ts": _utcnow_iso(),
            "event": event,
            "task_id": task_id,
            "conversation_id": conversation_id,
            "tool": tool,
        }
        if arguments is not None:
            record["arguments"] = redact_arguments(arguments)
        for key, value in (
            ("outcome", outcome), ("verification", verification),
            ("error", error), ("retries", retries), ("status", status),
        ):
            if value is not None:
                record[key] = value
        record.update(extra)
        line = json.dumps(record, ensure_ascii=False, default=str)
        self._logger.info(line)
        try:
            from jarvis.db.repositories import get_audit_repository

            get_audit_repository().insert(line)
        except Exception:
            pass


_audit_logger: AuditLogger | None = None


def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger
