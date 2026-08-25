from __future__ import annotations

import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from jarvis.core.errors import ToolError
from jarvis.core.retry import run_with_retries

_PRIMITIVE_TYPES: dict[str, tuple] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


class Risk(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class ToolContext:
    task_id: str | None = None
    conversation_id: str | None = None


@dataclass
class ToolResult:
    success: bool
    output: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {"success": self.success, "output": self.output, "evidence": self.evidence},
            ensure_ascii=False,
            default=str,
        )


@dataclass
class VerificationResult:
    passed: bool
    method: str
    detail: str


VERIFIED_OK = VerificationResult(passed=True, method="intrinsic", detail="no independent check defined")

TOOL_EXECUTION_TIMEOUT_KIND = "timeout"


class Tool(ABC):
    name: str = ""
    description: str = ""
    parameters: dict = {"type": "object", "properties": {}, "required": []}
    risk: Risk = Risk.LOW
    timeout_s: float = 30.0
    max_attempts: int = 1
    retry_backoff_base_s: float = 0.8

    @property
    def intrinsic_verification(self) -> bool:
        return False

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise ToolError(
                "Arguments must be a JSON object.",
                tool=self.name,
                kind="invalid_params",
            )
        properties = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])
        cleaned: dict[str, Any] = {}
        for key in required:
            if key not in arguments or arguments[key] is None:
                raise ToolError(
                    f"Missing required argument '{key}'.",
                    tool=self.name,
                    kind="invalid_params",
                )
        allowed = set(properties.keys())
        for key, value in arguments.items():
            if key not in properties:
                continue
            expected = properties[key].get("type")
            if expected in _PRIMITIVE_TYPES:
                if expected == "number" and isinstance(value, bool):
                    raise ToolError(
                        f"Argument '{key}' must be a number.",
                        tool=self.name,
                        kind="invalid_params",
                    )
                if expected == "integer" and isinstance(value, bool):
                    raise ToolError(
                        f"Argument '{key}' must be an integer.",
                        tool=self.name,
                        kind="invalid_params",
                    )
                if not isinstance(value, _PRIMITIVE_TYPES[expected]):
                    raise ToolError(
                        f"Argument '{key}' must be of type {expected}.",
                        tool=self.name,
                        kind="invalid_params",
                    )
            cleaned[key] = value
        return cleaned

    async def execute(self, arguments: dict[str, Any], ctx: ToolContext) -> "ToolExecutionReport":
        try:
            cleaned = self.validate_arguments(arguments)
        except ToolError as exc:
            return ToolExecutionReport(
                tool=self.name,
                status="FAILED",
                result=None,
                verification=VerificationResult(False, "validation", exc.message),
                error=exc,
                attempts_used=0,
            )
        attempts_used = 0

        async def _attempt() -> ToolResult:
            nonlocal attempts_used
            attempts_used += 1
            try:
                return await asyncio.wait_for(
                    self.run(cleaned, ctx), timeout=self.timeout_s
                )
            except asyncio.TimeoutError as exc:
                raise ToolError(
                    f"Tool '{self.name}' timed out after {self.timeout_s:.0f}s.",
                    tool=self.name,
                    kind=TOOL_EXECUTION_TIMEOUT_KIND,
                ) from exc

        try:
            result = await run_with_retries(
                _attempt,
                tool_name=self.name,
                max_attempts=max(1, self.max_attempts),
                base_delay_s=self.retry_backoff_base_s,
            )
        except ToolError as exc:
            return ToolExecutionReport(
                tool=self.name,
                status="FAILED",
                result=None,
                verification=VerificationResult(False, "not_run", "execution failed"),
                error=exc,
                attempts_used=attempts_used,
            )

        if not result.success:
            return ToolExecutionReport(
                tool=self.name,
                status="FAILED",
                result=result,
                verification=VerificationResult(False, "reported_failure", result.output[:300]),
                error=ToolError(result.output[:500], tool=self.name, kind="internal"),
                attempts_used=attempts_used,
            )

        verification = await self.verify(cleaned, result)
        status = "COMPLETED_VERIFIED" if verification.passed else "UNVERIFIED"
        return ToolExecutionReport(
            tool=self.name,
            status=status,
            result=result,
            verification=verification,
            error=None,
            attempts_used=attempts_used,
        )

    @abstractmethod
    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult: ...

    async def verify(self, arguments: dict[str, Any], result: ToolResult) -> VerificationResult:
        if self.intrinsic_verification:
            return VerificationResult(True, "intrinsic", "operation is its own evidence")
        return VERIFIED_OK

    def sha256_of(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def openai_spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolExecutionReport:
    tool: str
    status: str
    result: ToolResult | None
    verification: VerificationResult
    error: ToolError | None
    attempts_used: int

    @property
    def ok(self) -> bool:
        return self.status == "COMPLETED_VERIFIED"

    def message_for_llm(self) -> str:
        if self.status == "COMPLETED_VERIFIED":
            payload = {
                "status": "verified_success",
                "output": self.result.output if self.result else "",
                "verification": {
                    "method": self.verification.method,
                    "detail": self.verification.detail,
                },
            }
        elif self.status == "UNVERIFIED":
            payload = {
                "status": "unverified_success",
                "output": self.result.output if self.result else "",
                "note": "Tool ran but could NOT independently confirm the effect. Do not claim confirmed success to the user.",
            }
        else:
            payload = {
                "status": "failed",
                "output": self.result.output if self.result and self.result.output else None,
                "error": {
                    "kind": self.error.kind if self.error else "internal",
                    "message": str(self.error.message) if self.error else "unknown failure",
                },
                "attempts": self.attempts_used,
            }
        return json.dumps(payload, ensure_ascii=False, default=str)
