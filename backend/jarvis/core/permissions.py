from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from jarvis.core.errors import ApprovalRequired, PermissionDenied
from jarvis.core.logging_setup import get_audit_logger


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"

    @classmethod
    def parse(cls, value: str) -> "RiskLevel":
        try:
            return cls(value.upper())
        except ValueError as exc:
            raise PermissionDenied(f"Unknown risk level: {value}") from exc

    @property
    def rank(self) -> int:
        return {"LOW": 0, "MEDIUM": 1, "HIGH": 2}[self.value]


@dataclass(frozen=True)
class PermissionPolicy:
    auto_allow_at_or_below: RiskLevel = RiskLevel.MEDIUM
    deny_tools: frozenset[str] = frozenset()
    always_confirm_tools: frozenset[str] = frozenset()

    def with_medium_confirmation(self) -> "PermissionPolicy":
        return PermissionPolicy(
            auto_allow_at_or_below=RiskLevel.LOW,
            deny_tools=self.deny_tools,
            always_confirm_tools=self.always_confirm_tools,
        )


DEFAULT_POLICY = PermissionPolicy()


class PermissionGate:
    def __init__(self, policy: PermissionPolicy | None = None):
        self.policy = policy or DEFAULT_POLICY
        self._audit = get_audit_logger()

    def check(
        self,
        tool_name: str,
        risk: RiskLevel,
        arguments: dict,
        *,
        approved: bool = False,
    ) -> str:
        if tool_name in self.policy.deny_tools:
            self._audit.log(
                "permission.denied",
                tool=tool_name,
                reason="tool_denylisted",
                arguments=arguments,
            )
            raise PermissionDenied(
                f"Tool '{tool_name}' is denied by security policy."
            )

        needs_approval = (
            risk.rank > self.policy.auto_allow_at_or_below.rank
            or tool_name in self.policy.always_confirm_tools
        )

        if needs_approval and not approved:
            self._audit.log(
                "permission.approval_required",
                tool=tool_name,
                risk=risk.value,
                arguments=arguments,
            )
            raise ApprovalRequired(tool_name, arguments, risk.value)

        outcome = "approved_by_user" if approved else "auto_allowed"
        self._audit.log(
            "permission.allowed",
            tool=tool_name,
            risk=risk.value,
            outcome=outcome,
            arguments=arguments,
        )
        return outcome
