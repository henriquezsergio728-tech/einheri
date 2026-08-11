from __future__ import annotations

from dataclasses import dataclass

import anyio
from mcp.server.mcpserver import MCPServer

from valhalla_ai.config import Settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.mcp_server.adapter import build_mcp_tool
from valhalla_ai.mcp_server.exports import McpServerExportService
from valhalla_ai.providers.ollama import OllamaProvider
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.mcp_server import McpServerExportRepository
from valhalla_ai.storage.tools import ToolApprovalRepository, ToolExecutionRepository
from valhalla_ai.storage.workspace import Workspace, WorkspaceRepository
from valhalla_ai.tools.builtins import build_tool_registry
from valhalla_ai.tools.executor import ToolExecutor
from valhalla_ai.tools.policy import ToolPolicy
from valhalla_ai.tools.registry import ToolRegistry


@dataclass
class McpServerRuntime:
    server: MCPServer
    provider: OllamaProvider
    workspace: Workspace
    registry: ToolRegistry
    executor: ToolExecutor

    async def close(self) -> None:
        await self.provider.close()


def build_native_registry(settings: Settings) -> tuple[ToolRegistry, OllamaProvider]:
    provider = OllamaProvider(str(settings.ollama.base_url), settings.ollama.timeout_seconds)
    knowledge = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    registry = build_tool_registry(
        settings,
        WorkspaceRepository(settings.storage.database_path),
        knowledge,
        provider,
    )
    return registry, provider


def build_runtime(settings: Settings, workspace_ref: str) -> McpServerRuntime:
    workspace = WorkspaceRepository(settings.storage.database_path).get_workspace(workspace_ref)
    registry, provider = build_native_registry(settings)
    executor = ToolExecutor(
        registry,
        ToolPolicy(),
        ToolExecutionRepository(settings.storage.database_path),
        ToolApprovalRepository(settings.storage.database_path),
        timeout_seconds=settings.tools.timeout_seconds,
        result_max_chars=settings.tools.result_max_chars,
        approval_ttl_seconds=settings.tools.approval_ttl_seconds,
    )
    export_service = McpServerExportService(
        McpServerExportRepository(settings.storage.database_path),
        registry,
    )
    server = MCPServer("valhalla-ai-mcp-server")
    for definition in export_service.exported_definitions():
        tool = build_mcp_tool(definition, executor, workspace)
        # The SDK owns stdio framing; Valhalla supplies a prebuilt tool to preserve its schema.
        server._tool_manager._tools[tool.name] = tool
    return McpServerRuntime(
        server=server,
        provider=provider,
        workspace=workspace,
        registry=registry,
        executor=executor,
    )


def run_stdio(settings: Settings, workspace_ref: str) -> None:
    runtime = build_runtime(settings, workspace_ref)
    try:
        anyio.run(runtime.server.run_stdio_async, backend="asyncio")
    finally:
        anyio.run(runtime.close)
