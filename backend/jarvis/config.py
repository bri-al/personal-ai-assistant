from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from jarvis.core.errors import ConfigError

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(_PROJECT_ROOT / ".env")


def _get_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer.") from exc


def _resolve_project_relative(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = (_PROJECT_ROOT / path).resolve()
    return path


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""))
    provider: str = field(default_factory=lambda: os.environ.get("JARVIS_PROVIDER", "openai").strip().lower())
    model: str = field(default_factory=lambda: os.environ.get("JARVIS_MODEL", "gpt-4o-mini"))
    assistant_name: str = field(
        default_factory=lambda: os.environ.get("JARVIS_ASSISTANT_NAME", "Cerlyne").strip() or "Assistant"
    )
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("JARVIS_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    db_url: str = field(
        default_factory=lambda: os.environ.get("JARVIS_DB_URL", f"sqlite:///{_PROJECT_ROOT / 'data' / 'jarvis.db'}")
    )
    workspace_root: Path = field(
        default_factory=lambda: _resolve_project_relative(
            os.environ.get("JARVIS_WORKSPACE_ROOT", str(_PROJECT_ROOT / "workspace"))
        )
    )
    log_level: str = field(default_factory=lambda: os.environ.get("JARVIS_LOG_LEVEL", "INFO"))
    max_tool_steps: int = field(default_factory=lambda: _get_int("JARVIS_MAX_TOOL_STEPS", 12))
    tool_timeout_s: float = field(default_factory=lambda: _get_int("JARVIS_TOOL_TIMEOUT_S", 30))
    medium_risk_confirm: bool = field(default_factory=lambda: _get_bool("JARVIS_MEDIUM_RISK_CONFIRM", False))
    terminal_allowlist: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            cmd.strip()
            for cmd in os.environ.get("JARVIS_TERMINAL_ALLOWLIST", "").split(",")
            if cmd.strip()
        )
    )
    tavily_api_key: str = field(default_factory=lambda: os.environ.get("TAVILY_API_KEY", ""))
    semantic_memory_enabled: bool = field(default_factory=lambda: _get_bool("JARVIS_SEMANTIC_MEMORY", False))
    history_message_limit: int = field(default_factory=lambda: _get_int("JARVIS_HISTORY_MESSAGE_LIMIT", 24))

    @property
    def sqlite_path(self) -> Path | None:
        if self.db_url.startswith("sqlite:///"):
            raw = self.db_url[len("sqlite:///"):]
            path = Path(raw)
            return path if path.is_absolute() else (_PROJECT_ROOT / raw).resolve()
        return None

    def validate_database_url(self) -> None:
        if self.provider not in {"openai", "gemini"}:
            raise ConfigError("JARVIS_PROVIDER must be 'openai' or 'gemini'.")
        if not (
            self.db_url.startswith("sqlite:///")
            or self.db_url.startswith("postgresql://")
            or self.db_url.startswith("postgres://")
        ):
            raise ConfigError(
                "JARVIS_DB_URL must be a sqlite:/// or postgresql:// URL. "
                "PostgreSQL support arrives with the production-infrastructure phase; "
                "SQLite is the current default."
            )
        if self.db_url.startswith(("postgresql://", "postgres://")):
            raise ConfigError(
                "PostgreSQL backend is planned but not yet implemented in this phase. "
                "Use sqlite:/// for now."
            )


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.validate_database_url()
        _settings.workspace_root.mkdir(parents=True, exist_ok=True)
        _settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True) if _settings.sqlite_path else None
    return _settings


def reset_settings() -> None:
    global _settings
    _settings = None
