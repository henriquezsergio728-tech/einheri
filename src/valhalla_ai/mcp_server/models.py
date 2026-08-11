from __future__ import annotations

from dataclasses import dataclass

from valhalla_ai.tools.models import ToolRisk

MCP_EXPORT_BACKEND_NOT_SUPPORTED = "MCP_EXPORT_BACKEND_NOT_SUPPORTED"
MCP_EXPORT_RISK_NOT_SUPPORTED = "MCP_EXPORT_RISK_NOT_SUPPORTED"
MCP_EXPORT_TOOL_NOT_FOUND = "MCP_EXPORT_TOOL_NOT_FOUND"


@dataclass(frozen=True)
class McpServerExportState:
    tool_name: str
    risk: ToolRisk | str
    backend: str
    exported: bool
    eligible: bool
    reason: str | None = None
    description: str = ""
