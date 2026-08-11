from __future__ import annotations

from valhalla_ai.mcp_server.models import (
    MCP_EXPORT_BACKEND_NOT_SUPPORTED,
    MCP_EXPORT_RISK_NOT_SUPPORTED,
    MCP_EXPORT_TOOL_NOT_FOUND,
    McpServerExportState,
)
from valhalla_ai.storage.mcp_server import McpServerExportRepository
from valhalla_ai.tools.models import ToolDefinition, ToolRisk, ToolSpec
from valhalla_ai.tools.registry import ToolRegistry


class McpServerExportError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class McpServerExportService:
    def __init__(self, repository: McpServerExportRepository, registry: ToolRegistry) -> None:
        self.repository = repository
        self.registry = registry

    def list_states(self) -> list[McpServerExportState]:
        rows = {record.tool_name: record for record in self.repository.list()}
        states: list[McpServerExportState] = []
        for spec in self.registry.list():
            eligible, reason = export_eligibility(spec)
            states.append(
                McpServerExportState(
                    tool_name=spec.name,
                    risk=spec.risk,
                    backend=spec.backend,
                    exported=bool(rows.get(spec.name) and rows[spec.name].enabled),
                    eligible=eligible,
                    reason=reason,
                    description=spec.description,
                )
            )
        for name, row in rows.items():
            if self.registry.get(name) is None:
                states.append(
                    McpServerExportState(
                        tool_name=name,
                        risk="UNKNOWN",
                        backend="unknown",
                        exported=row.enabled,
                        eligible=False,
                        reason=MCP_EXPORT_TOOL_NOT_FOUND,
                    )
                )
        return sorted(states, key=lambda item: item.tool_name)

    def export_tool(self, tool_name: str) -> McpServerExportState:
        definition = self.registry.get(tool_name)
        if definition is None:
            raise McpServerExportError(
                MCP_EXPORT_TOOL_NOT_FOUND,
                f"tool is not registered: {tool_name}",
            )
        eligible, reason = export_eligibility(definition.spec)
        if not eligible:
            assert reason is not None
            raise McpServerExportError(reason, f"tool cannot be exported: {tool_name}")
        self.repository.set_enabled(tool_name, True)
        return McpServerExportState(
            tool_name=tool_name,
            risk=definition.spec.risk,
            backend=definition.spec.backend,
            exported=True,
            eligible=True,
            description=definition.spec.description,
        )

    def unexport_tool(self, tool_name: str) -> McpServerExportState:
        definition = self.registry.get(tool_name)
        if definition is None:
            self.repository.set_enabled(tool_name, False)
            return McpServerExportState(
                tool_name=tool_name,
                risk="UNKNOWN",
                backend="unknown",
                exported=False,
                eligible=False,
                reason=MCP_EXPORT_TOOL_NOT_FOUND,
            )
        eligible, reason = export_eligibility(definition.spec)
        self.repository.set_enabled(tool_name, False)
        return McpServerExportState(
            tool_name=tool_name,
            risk=definition.spec.risk,
            backend=definition.spec.backend,
            exported=False,
            eligible=eligible,
            reason=reason,
            description=definition.spec.description,
        )

    def exported_definitions(self) -> list[ToolDefinition]:
        definitions: list[ToolDefinition] = []
        for name in self.repository.enabled_tool_names():
            definition = self.registry.get(name)
            if definition is None:
                continue
            eligible, _reason = export_eligibility(definition.spec)
            if eligible:
                definitions.append(definition)
        return definitions


def export_eligibility(spec: ToolSpec) -> tuple[bool, str | None]:
    if spec.backend != "native" or (spec.origin or "").startswith("mcp:"):
        return False, MCP_EXPORT_BACKEND_NOT_SUPPORTED
    if spec.risk != ToolRisk.READ_ONLY or spec.mutates:
        return False, MCP_EXPORT_RISK_NOT_SUPPORTED
    return True, None
