from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from einheri.config import McpServerConfig, Settings
from einheri.mcp_gateway.client import LocalStdioMcpClient, McpClientError
from einheri.mcp_gateway.configuration import McpConfigurationService
from einheri.mcp_gateway.models import import_by_remote
from einheri.tools.models import (
    ToolDefinition,
    ToolExecutionContext,
    ToolPermission,
    ToolRisk,
    ToolSpec,
)
from einheri.tools.registry import ToolRegistry


class McpToolInput(BaseModel):
    model_config = ConfigDict(extra="allow")


def _runtime_client(settings: Settings, server: McpServerConfig) -> LocalStdioMcpClient:
    return LocalStdioMcpClient(
        server,
        max_schema_chars=settings.mcp.max_schema_chars,
        max_description_chars=settings.mcp.max_description_chars,
        stderr_max_chars=settings.mcp.stderr_max_chars,
        reusable=False,
    )


async def close_mcp_runtime_sessions() -> None:
    return None


async def import_mcp_tools(settings: Settings, registry: ToolRegistry) -> list[str]:
    imported: list[str] = []
    native_names = {spec.name for spec in registry.list()}
    config_service = McpConfigurationService(settings)
    if not config_service.override_active:
        for server, descriptor in config_service.importable_tools():
            if descriptor.einheri_name in native_names or registry.get(descriptor.einheri_name):
                continue
            registry.register(_definition(settings, server, descriptor.remote_name, descriptor))
            imported.append(descriptor.einheri_name)
        return imported
    if not settings.mcp.enabled:
        return []
    for server in settings.mcp.servers:
        if not server.enabled:
            continue
        client = LocalStdioMcpClient(
            server,
            max_schema_chars=settings.mcp.max_schema_chars,
            max_description_chars=settings.mcp.max_description_chars,
            stderr_max_chars=settings.mcp.stderr_max_chars,
        )
        try:
            descriptors = await client.discover(settings.mcp.max_tools_per_server)
        except McpClientError:
            continue
        for descriptor in descriptors:
            policy = import_by_remote(server, descriptor.remote_name)
            if policy is None or not policy.enabled:
                continue
            if descriptor.einheri_name in native_names or registry.get(descriptor.einheri_name):
                continue
            if policy.risk != "READ_ONLY":
                continue
            registry.register(_definition(settings, server, descriptor.remote_name, descriptor))
            imported.append(descriptor.einheri_name)
    return imported


def _definition(
    settings: Settings,
    server: McpServerConfig,
    remote_name: str,
    descriptor,
) -> ToolDefinition:
    async def handler(args: McpToolInput, _context: ToolExecutionContext) -> dict[str, Any]:
        client = _runtime_client(settings, server)
        result = await client.call_tool(remote_name, args.model_dump())
        if not result.success:
            raise RuntimeError(result.error_code or "MCP_TOOL_ERROR")
        content = dict(result.content)
        content.setdefault("_mcp", {"server": server.name, "remote_tool": remote_name})
        return content

    return ToolDefinition(
        spec=ToolSpec(
            name=descriptor.einheri_name,
            description=str(descriptor.description)[: settings.mcp.max_description_chars],
            input_schema=_provider_schema(descriptor.input_schema),
            risk=ToolRisk.READ_ONLY,
            workspace_required=bool(descriptor.workspace_required),
            approval=ToolPermission.AUTO,
            backend="mcp",
            origin=f"mcp:{server.name}:{remote_name}",
        ),
        input_model=McpToolInput,
        handler=handler,
    )


def _provider_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "additionalProperties": True}
    if schema.get("x-einheri-blocked") == "schema_too_large":
        return {"type": "object", "additionalProperties": True}
    return schema
