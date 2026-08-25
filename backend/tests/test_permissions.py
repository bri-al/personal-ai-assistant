import pytest

from jarvis.core.errors import ApprovalRequired, PermissionDenied
from jarvis.core.permissions import DEFAULT_POLICY, PermissionGate, PermissionPolicy, RiskLevel


def test_low_risk_auto_allowed():
    gate = PermissionGate(DEFAULT_POLICY)
    outcome = gate.check("web_search", RiskLevel.LOW, {"query": "x"})
    assert outcome == "auto_allowed"


def test_high_risk_requires_approval():
    gate = PermissionGate(DEFAULT_POLICY)
    with pytest.raises(ApprovalRequired) as excinfo:
        gate.check("fs_delete", RiskLevel.HIGH, {"path": "a.txt"})
    assert excinfo.value.tool == "fs_delete"


def test_approved_high_risk_passes():
    gate = PermissionGate(DEFAULT_POLICY)
    outcome = gate.check("fs_delete", RiskLevel.HIGH, {"path": "a.txt"}, approved=True)
    assert outcome == "approved_by_user"


def test_medium_confirmation_policy_demands_approval():
    strict = PermissionPolicy().with_medium_confirmation()
    gate = PermissionGate(strict)
    with pytest.raises(ApprovalRequired):
        gate.check("fs_write", RiskLevel.MEDIUM, {"path": "a.txt"})


def test_denylisted_tool_never_passes_even_with_approval():
    policy = PermissionPolicy(deny_tools=frozenset({"danger_tool"}))
    gate = PermissionGate(policy)
    with pytest.raises(PermissionDenied):
        gate.check("danger_tool", RiskLevel.LOW, {}, approved=True)


def test_risk_level_parse_rejects_garbage():
    with pytest.raises(PermissionDenied):
        RiskLevel.parse("EXPLOSIVE")
