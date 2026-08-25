from __future__ import annotations

from typing import Any

KINDS = {
    "network",
    "api",
    "auth",
    "rate_limit",
    "invalid_params",
    "timeout",
    "permission",
    "not_found",
    "io",
    "conflict",
    "internal",
}

RETRYABLE_KINDS = {"network", "rate_limit", "timeout", "api"}


class JarvisError(Exception):
    kind = "internal"
    retryable = False

    def __init__(self, message: str, *, detail: Any | None = None):
        super().__init__(message)
        self.message = message
        self.detail = detail


class ConfigError(JarvisError):
    kind = "internal"


class LLMError(JarvisError):
    def __init__(
        self,
        message: str,
        *,
        kind: str = "api",
        detail: Any | None = None,
    ):
        super().__init__(message, detail=detail)
        self.kind = kind
        self.retryable = kind in RETRYABLE_KINDS


class ToolError(JarvisError):
    def __init__(
        self,
        message: str,
        *,
        tool: str,
        kind: str = "internal",
        detail: Any | None = None,
    ):
        if kind not in KINDS:
            kind = "internal"
        super().__init__(message, detail=detail)
        self.tool = tool
        self.kind = kind
        self.retryable = kind in RETRYABLE_KINDS


class PermissionDenied(JarvisError):
    kind = "permission"


class ApprovalRequired(JarvisError):
    kind = "permission"

    def __init__(self, tool: str, arguments: dict[str, Any], risk: str):
        super().__init__(
            f"Tool '{tool}' requires user approval (risk={risk})."
        )
        self.tool = tool
        self.arguments = arguments
        self.risk = risk


class VerificationError(JarvisError):
    kind = "internal"


class UserCancelled(JarvisError):
    kind = "permission"
