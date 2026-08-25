from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from jarvis.config import Settings
from jarvis.core.errors import ToolError
from jarvis.tools.base import Risk, Tool, ToolContext, ToolResult, VerificationResult

MAX_READ_BYTES = 200_000


class SandboxMixin:
    def __init__(self, workspace_root: Path):
        self.root = workspace_root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve_in_sandbox(self, relative_path: str) -> Path:
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ToolError("Path must be a non-empty string.", tool=self.name, kind="invalid_params")
        candidate = Path(relative_path)
        if candidate.is_absolute() or candidate.drive or candidate.root:
            raise ToolError(
                "Only paths inside the JARVIS workspace are permitted.",
                tool=self.name,
                kind="permission",
            )
        resolved = (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ToolError(
                "Path escapes the JARVIS workspace sandbox.",
                tool=self.name,
                kind="permission",
            ) from exc
        return resolved

    def describe(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.root))
        except ValueError:
            return str(path)


class FsListTool(SandboxMixin, Tool):
    name = "fs_list"
    description = (
        "List files and folders in a directory of the JARVIS workspace. "
        "Paths are relative to the workspace root."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory path relative to workspace root ('.' for root)."}
        },
        "required": [],
    }
    risk = Risk.LOW

    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = self.resolve_in_sandbox(arguments.get("path") or ".")
        if not target.exists():
            raise ToolError(f"Path does not exist: {arguments.get('path')}", tool=self.name, kind="not_found")
        if not target.is_dir():
            raise ToolError(f"Not a directory: {arguments.get('path')}", tool=self.name, kind="invalid_params")
        entries = []
        for child in sorted(target.iterdir()):
            kind = "dir" if child.is_dir() else "file"
            size = child.stat().st_size if child.is_file() else 0
            entries.append({"name": child.name, "type": kind, "size": size})
        listing = "\n".join(
            f"{e['type']:<5} {e['size']:>10}  {e['name']}" for e in entries
        ) or "(empty directory)"
        return ToolResult(True, f"Contents of '{self.describe(target)}':\n{listing}", {"count": len(entries)})

    async def verify(self, arguments, result) -> VerificationResult:
        target = self.resolve_in_sandbox(arguments.get("path") or ".")
        ok = target.is_dir()
        return VerificationResult(ok, "filesystem_restat", f"directory_exists={ok}")


class FsReadTool(SandboxMixin, Tool):
    name = "fs_read"
    description = "Read a text file from the JARVIS workspace and return its contents."
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "File path relative to workspace root."}},
        "required": ["path"],
    }
    risk = Risk.LOW

    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = self.resolve_in_sandbox(arguments["path"])
        if not target.is_file():
            raise ToolError(f"File does not exist: {arguments['path']}", tool=self.name, kind="not_found")
        data = target.read_bytes()
        truncated = len(data) > MAX_READ_BYTES
        text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
        digest = self.sha256_of(data)
        suffix = "\n[...FILE TRUNCATED...]" if truncated else ""
        return ToolResult(
            True,
            f"# File: {self.describe(target)}\n{text}{suffix}",
            {"sha256": digest, "bytes": len(data), "truncated": truncated},
        )

    async def verify(self, arguments, result) -> VerificationResult:
        target = self.resolve_in_sandbox(arguments["path"])
        if not target.is_file():
            return VerificationResult(False, "filesystem_restat", "file disappeared after read")
        reread_digest = self.sha256_of(target.read_bytes())
        expected = result.evidence.get("sha256")
        ok = reread_digest == expected
        return VerificationResult(ok, "content_hash_match", f"sha256_match={ok}")


class FsWriteTool(SandboxMixin, Tool):
    name = "fs_write"
    description = "Create or overwrite a text file in the JARVIS workspace."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to workspace root."},
            "content": {"type": "string", "description": "Full text content to write."},
        },
        "required": ["path", "content"],
    }
    risk = Risk.MEDIUM

    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = self.resolve_in_sandbox(arguments["path"])
        if target.is_dir():
            raise ToolError(f"Path is a directory: {arguments['path']}", tool=self.name, kind="conflict")
        payload = arguments["content"].encode("utf-8")
        expected_digest = self.sha256_of(payload)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        rel = self.describe(target)
        return ToolResult(
            True,
            f"Wrote {len(payload)} bytes to '{rel}'.",
            {"path": rel, "bytes": len(payload), "expected_sha256": expected_digest},
        )

    async def verify(self, arguments, result) -> VerificationResult:
        target = self.resolve_in_sandbox(arguments["path"])
        if not target.is_file():
            return VerificationResult(False, "filesystem_restat", "file missing after write")
        actual = self.sha256_of(target.read_bytes())
        expected = result.evidence.get("expected_sha256")
        ok = actual == expected
        return VerificationResult(
            ok,
            "content_hash_roundtrip",
            f"sha256 {'matches' if ok else 'MISMATCH'} ({actual[:12]} vs {str(expected)[:12]})",
        )


class FsMkdirTool(SandboxMixin, Tool):
    name = "fs_mkdir"
    description = "Create a directory (including parents) in the JARVIS workspace."
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Directory path relative to workspace root."}},
        "required": ["path"],
    }
    risk = Risk.MEDIUM

    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = self.resolve_in_sandbox(arguments["path"])
        if target.exists() and not target.is_dir():
            raise ToolError(f"A file already exists at that path.", tool=self.name, kind="conflict")
        target.mkdir(parents=True, exist_ok=True)
        rel = self.describe(target)
        return ToolResult(True, f"Created directory '{rel}'.", {"path": rel})

    async def verify(self, arguments, result) -> VerificationResult:
        target = self.resolve_in_sandbox(arguments["path"])
        ok = target.is_dir()
        return VerificationResult(ok, "filesystem_restat", f"directory_exists={ok}")


class FsDeleteTool(SandboxMixin, Tool):
    name = "fs_delete"
    description = (
        "Delete a file or an EMPTY directory from the JARVIS workspace. "
        "High-risk operation that requires explicit user approval."
    )
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Path relative to workspace root."}},
        "required": ["path"],
    }
    risk = Risk.HIGH
    intrinsic_verification = False

    async def run(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        target = self.resolve_in_sandbox(arguments["path"])
        if target == self.root:
            raise ToolError("Refusing to delete the workspace root.", tool=self.name, kind="permission")
        if not target.exists():
            raise ToolError(f"Path does not exist: {arguments['path']}", tool=self.name, kind="not_found")
        rel = self.describe(target)
        if target.is_dir():
            remaining = [p.name for p in target.iterdir()]
            if remaining:
                raise ToolError(
                    f"Directory not empty ({len(remaining)} items); refusing non-recursive delete.",
                    tool=self.name,
                    kind="conflict",
                )
            target.rmdir()
        else:
            target.unlink()
        return ToolResult(True, f"Deleted '{rel}'.", {"path": rel})

    async def verify(self, arguments, result) -> VerificationResult:
        target = self.resolve_in_sandbox(arguments["path"])
        gone = not target.exists()
        return VerificationResult(gone, "filesystem_restat", f"path_gone={gone}")


def build_file_tools(workspace_root: Path, settings: Settings | None = None) -> list[Tool]:
    return [
        FsListTool(workspace_root),
        FsReadTool(workspace_root),
        FsWriteTool(workspace_root),
        FsMkdirTool(workspace_root),
        FsDeleteTool(workspace_root),
    ]
