from __future__ import annotations

import os
import platform
import socket
from dataclasses import dataclass

import httpx

from jarvis.config import get_settings
from jarvis.core.llm import LLMClient
from jarvis.tools.registry import ToolRegistry


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str


async def run_diagnostics(registry: ToolRegistry | None = None) -> list[CheckResult]:
    from jarvis.db.repositories import get_db, get_repositories

    results: list[CheckResult] = []
    settings = get_settings()

    results.append(await _check_config(settings))

    try:
        db = get_db()
        detail = db.healthcheck()
        repos = get_repositories()
        repos.state.set("diagnostics_last_run", "ok")
        results.append(CheckResult("DATABASE", "PASS", detail))
    except Exception as exc:
        results.append(CheckResult("DATABASE", "FAIL", str(exc)[:200]))

    results.append(await _check_ai(settings))
    results.append(await _check_internet())
    results.append(_check_tools(registry))
    results.append(_check_workspace(settings))
    results.append(_check_security(settings))

    voice = _check_voice(settings)
    results.append(voice)
    return results


async def _check_config(settings) -> CheckResult:
    problems = []
    if settings.provider == "openai" and not settings.openai_api_key:
        problems.append("OPENAI_API_KEY missing")
    if settings.provider == "gemini" and not settings.gemini_api_key:
        problems.append("GEMINI_API_KEY missing")
    if problems:
        return CheckResult("CONFIG", "WARN", "; ".join(problems))
    return CheckResult("CONFIG", "PASS", f"provider={settings.provider}")


async def _check_ai(settings) -> CheckResult:
    llm = LLMClient(settings)
    label = f"AI ({settings.provider})"
    try:
        await llm.client.models.list()
        return CheckResult(label, "PASS", f"reachable, model={llm.model_name}")
    except Exception as exc:
        reason = getattr(exc, "message", None) or str(exc)
        return CheckResult(label, "FAIL", reason[:200])


async def _check_internet() -> CheckResult:
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            response = await client.head("https://www.google.com/generate_204")
        if response.status_code < 500:
            return CheckResult("INTERNET", "PASS", f"HTTP {response.status_code}")
        return CheckResult("INTERNET", "FAIL", f"HTTP {response.status_code}")
    except Exception as exc:
        return CheckResult("INTERNET", "FAIL", str(exc)[:200])


def _check_tools(registry: ToolRegistry | None) -> CheckResult:
    if registry is None:
        return CheckResult("TOOLS", "FAIL", "registry not initialized")
    report = registry.integrity_report()
    broken = {name: detail for name, detail in report.items() if detail != "OK"}
    if broken:
        return CheckResult("TOOLS", "FAIL", "; ".join(f"{k}: {v}" for k, v in broken.items()))
    return CheckResult("TOOLS", "PASS", f"{len(report)} tools OK: {', '.join(report.keys())}")


def _check_workspace(settings) -> CheckResult:
    import tempfile
    from pathlib import Path

    probe = Path(settings.workspace_root) / ".diag_probe"
    try:
        settings.workspace_root.mkdir(parents=True, exist_ok=True)
        probe.write_text("probe", encoding="utf-8")
        if probe.read_text(encoding="utf-8") == "probe":
            probe.unlink()
            if not probe.exists():
                return CheckResult("WORKSPACE", "PASS", str(settings.workspace_root))
        raise IOError("roundtrip mismatch")
    except Exception as exc:
        return CheckResult("WORKSPACE", "FAIL", str(exc)[:200])


def _check_security(settings) -> CheckResult:
    issues = []
    if os.environ.get("OPENAI_API_KEY") and len(os.environ["OPENAI_API_KEY"]) < 20:
        issues.append("OPENAI_API_KEY looks malformed")
    if not settings.workspace_root.resolve():
        issues.append("workspace root unresolved")
    if issues:
        return CheckResult("SECURITY", "WARN", "; ".join(issues))
    sandbox_note = "file tools sandboxed to workspace"
    return CheckResult("SECURITY", "PASS", sandbox_note)


def _check_voice(settings) -> CheckResult:
    try:
        import pyttsx3

        engine = pyttsx3.init()
        voices = len(engine.getProperty("voices"))
        engine.stop()
        if voices == 0:
            return CheckResult("VOICE", "WARN", "TTS initialized but no voices found")
    except Exception as exc:
        return CheckResult("VOICE", "WARN", f"TTS unavailable: {str(exc)[:120]}")
    if settings.provider != "gemini" or not settings.gemini_api_key:
        return CheckResult("VOICE", "WARN", "TTS OK; STT needs JARVIS_PROVIDER=gemini")
    return CheckResult("VOICE", "PASS", f"TTS ready ({voices} voices), STT via Gemini")


def render_diagnostics(results: list[CheckResult]) -> str:
    label_width = max(len(r.name) for r in results + [CheckResult("SYSTEM STATUS", "", "")]) + 3
    lines = ["SYSTEM DIAGNOSTICS", ""]
    for r in results:
        lines.append(f"{r.name.ljust(label_width)} {r.status.ljust(6)} {r.detail}")
    hard_failures = [r for r in results if r.status == "FAIL"]
    warnings = [r for r in results if r.status == "WARN"]
    overall = "HEALTHY" if not hard_failures and not warnings else (
        "DEGRADED" if not hard_failures else "UNHEALTHY"
    )
    lines += ["", f"SYSTEM STATUS: {overall}"]
    if warnings:
        lines.append(f"({len(warnings)} warning(s): {', '.join(r.name for r in warnings)})")
    if hard_failures:
        lines.append(f"({len(hard_failures)} failure(s): {', '.join(r.name for r in hard_failures)})")
    return "\n".join(lines)
