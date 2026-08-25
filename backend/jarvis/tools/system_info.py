from __future__ import annotations

import os
import platform
import shutil
import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from jarvis.tools.base import Risk, Tool, ToolContext, ToolResult, VerificationResult


class SystemReportTool(Tool):
    name = "sys_report"
    description = (
        "Report basic facts about the machine running JARVIS: OS, Python version, "
        "CPU count, and free disk space."
    )
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = Risk.LOW

    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        usage = shutil.disk_usage(os.path.expanduser("~"))
        lines = [
            f"os: {platform.system()} {platform.release()} ({platform.machine()})",
            f"python: {platform.python_version()}",
            f"cpu_count: {os.cpu_count()}",
            f"disk_free_gb: {usage.free / 1e9:.1f}",
        ]
        return ToolResult(True, "\n".join(lines), {})

    async def verify(self, arguments: dict, result: ToolResult) -> VerificationResult:
        return VerificationResult(True, "intrinsic", "read-only report")


class TimeNowTool(Tool):
    name = "time_now"
    description = "Get the current date and time (local and UTC) including weekday."
    parameters = {"type": "object", "properties": {}, "required": []}
    risk = Risk.LOW

    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        local_tz = datetime.now().astimezone().tzinfo
        local_name = getattr(local_tz, "key", None) or time.tzname[0]
        try:
            local_zone = ZoneInfo(local_name)
        except Exception:
            local_zone = local_tz
        now_local = datetime.now(local_zone)
        now_utc = datetime.now(ZoneInfo("UTC"))
        text = (
            f"local: {now_local.strftime('%A %Y-%m-%d %H:%M:%S %Z')} ({local_name})\n"
            f"utc: {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}"
        )
        return ToolResult(True, text, {"epoch": now_utc.timestamp()})

    async def verify(self, arguments: dict, result: ToolResult) -> VerificationResult:
        return VerificationResult(True, "intrinsic", "clock read")


def build_system_tools() -> list[Tool]:
    return [SystemReportTool(), TimeNowTool()]
