from __future__ import annotations

import logging
from typing import Any

from jarvis.core.errors import ToolError
from jarvis.tools.base import Tool

logger = logging.getLogger("jarvis.registry")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError("Tool must define a name.")
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name}")
        self._validate_schema(tool)
        self._tools[tool.name] = tool
        logger.info("registered tool=%s risk=%s", tool.name, tool.risk.value)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool '{name}'.", tool=name, kind="invalid_params")
        return tool

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def all_tools(self) -> list[Tool]:
        return [self._tools[name] for name in self.names()]

    def openai_specs(self) -> list[dict[str, Any]]:
        return [tool.openai_spec() for tool in self.all_tools()]

    def integrity_report(self) -> dict[str, str]:
        report: dict[str, str] = {}
        for tool in self.all_tools():
            problems: list[str] = []
            if not tool.description:
                problems.append("missing description")
            params = tool.parameters
            if params.get("type") != "object":
                problems.append("parameters.type != object")
            required = params.get("required", [])
            properties = params.get("properties", {})
            missing = [r for r in required if r not in properties]
            if missing:
                problems.append(f"required-not-in-properties: {missing}")
            report[tool.name] = "OK" if not problems else "; ".join(problems)
        return report

    @staticmethod
    def _validate_schema(tool: Tool) -> None:
        params = tool.parameters
        if not isinstance(params, dict) or params.get("type") != "object":
            raise ValueError(f"Tool '{tool.name}' has invalid parameter schema.")
        for req in params.get("required", []):
            if req not in params.get("properties", {}):
                raise ValueError(
                    f"Tool '{tool.name}': required arg '{req}' not declared in properties."
                )
