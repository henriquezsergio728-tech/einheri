from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from einheri.config import McpServerConfig, Settings
from einheri.mcp_gateway.client import LocalStdioMcpClient, McpClientError
from einheri.mcp_gateway.configuration import McpConfigurationError, McpConfigurationService
from einheri.mcp_gateway.models import import_by_remote
from einheri.mcp_gateway.session_manager import McpSessionManager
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


async def import_mcp_tools(
    settings: Settings,
    registry: ToolRegistry,
    session_manager: McpSessionManager | None = None,
) -> list[str]:
    imported: list[str] = []
    native_names = {spec.name for spec in registry.list()}
    config_service = McpConfigurationService(settings)
    if not config_service.override_active:
        for server, descriptor in config_service.importable_tools():
            if descriptor.einheri_name in native_names or registry.get(descriptor.einheri_name):
                continue
            registry.register(
                _definition(
                    settings,
                    server,
                    descriptor.remote_name,
                    descriptor,
                    session_manager=session_manager,
                    persistent=True,
                )
            )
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
    *,
    session_manager: McpSessionManager | None = None,
    persistent: bool = False,
) -> ToolDefinition:
    async def handler(args: McpToolInput, _context: ToolExecutionContext) -> dict[str, Any]:
        runtime_server = server
        if persistent:
            runtime_server = _authorized_runtime_server(settings, server.name, remote_name)
        if session_manager is not None and persistent:
            result = await session_manager.call_tool(
                runtime_server,
                remote_name,
                args.model_dump(),
            )
        else:
            client = _runtime_client(settings, runtime_server)
            result = await client.call_tool(remote_name, args.model_dump())
        if not result.success:
            raise RuntimeError(result.error_code or "MCP_TOOL_ERROR")
        content = dict(result.content)
        content.setdefault("_mcp", {"server": runtime_server.name, "remote_tool": remote_name})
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


def _authorized_runtime_server(
    settings: Settings,
    server_name: str,
    remote_name: str,
) -> McpServerConfig:
    service = McpConfigurationService(settings)
    try:
        runtime_server = service.runtime_server(server_name)
        states = {state["remote_name"]: state for state in service.tool_states(server_name)}
    except McpConfigurationError as exc:
        raise McpClientError(exc.code, exc.message) from exc
    state = states.get(remote_name)
    if state is None or state["state"] != "ALLOWED" or state["risk"] != "READ_ONLY":
        status = state["state"] if state else "missing"
        raise McpClientError(
            "MCP_TOOL_NOT_ALLOWED",
            f"MCP tool is not allowed by current policy: {status}.",
        )
    return runtime_server
