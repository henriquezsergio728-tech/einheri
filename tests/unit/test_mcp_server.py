from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import BaseModel
from typer.testing import CliRunner

from tests.fixtures.fakes import FakeProvider
from valhalla_ai.cli import main as cli_main
from valhalla_ai.config import Settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.mcp_server.exports import McpServerExportError, McpServerExportService
from valhalla_ai.mcp_server.models import (
    MCP_EXPORT_BACKEND_NOT_SUPPORTED,
    MCP_EXPORT_RISK_NOT_SUPPORTED,
)
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.mcp_server import McpServerExportRepository
from valhalla_ai.storage.workspace import WorkspaceRepository
from valhalla_ai.tools.builtins import build_tool_registry
from valhalla_ai.tools.models import ToolDefinition, ToolRisk, ToolSpec
from valhalla_ai.tools.registry import ToolRegistry


def _settings(tmp_path: Path) -> Settings:
    return Settings(storage={"database_path": tmp_path / "ai.db"})


def _workspace(settings: Settings, root: Path):
    root.mkdir()
    collection = KnowledgeRepository(settings.storage.database_path).create_collection("phase5a")
    return WorkspaceRepository(settings.storage.database_path).create_workspace(
        name="phase5a",
        canonical_root=root,
        collection_id=collection.collection_id,
    )


def _registry(settings: Settings) -> ToolRegistry:
    knowledge = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        FakeProvider(),
    )
    return build_tool_registry(
        settings,
        WorkspaceRepository(settings.storage.database_path),
        knowledge,
        FakeProvider(),
    )


def _service(settings: Settings) -> McpServerExportService:
    return McpServerExportService(
        McpServerExportRepository(settings.storage.database_path),
        _registry(settings),
    )


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _python_command() -> str:
    return (_project_root() / ".venv" / "bin" / "python").as_posix()


def _stdio_env(settings: Settings) -> dict[str, str]:
    env = os.environ.copy()
    env["VALHALLA_AI_DATABASE_PATH"] = str(settings.storage.database_path)
    env["UV_CACHE_DIR"] = "/tmp/valhalla-uv-cache"
    env.pop("VALHALLA_AI_MCP_SERVERS_JSON", None)
    env.pop("OPENAI_API_KEY", None)
    return env


def _json_content(result) -> dict[str, Any]:
    return json.loads(result.content[0].text)


def test_mcp_server_exports_are_deny_by_default_and_persist(tmp_path):
    settings = _settings(tmp_path)
    service = _service(settings)

    states = {state.tool_name: state for state in service.list_states()}
    assert states["workspace.info"].eligible is True
    assert states["workspace.info"].exported is False
    assert states["workspace.patch"].eligible is False
    assert states["workspace.patch"].reason == MCP_EXPORT_RISK_NOT_SUPPORTED

    exported = service.export_tool("workspace.info")
    assert exported.exported is True
    assert McpServerExportRepository(settings.storage.database_path).enabled_tool_names() == [
        "workspace.info"
    ]

    unexported = service.unexport_tool("workspace.info")
    assert unexported.exported is False
    assert McpServerExportRepository(settings.storage.database_path).enabled_tool_names() == []


def test_mcp_server_rejects_mutating_and_mcp_backed_tools(tmp_path):
    settings = _settings(tmp_path)
    service = _service(settings)

    with pytest.raises(McpServerExportError) as mutation:
        service.export_tool("workspace.patch")
    assert mutation.value.code == MCP_EXPORT_RISK_NOT_SUPPORTED

    class EmptyInput(BaseModel):
        pass

    async def handler(_args: EmptyInput, _context):
        return {}

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            spec=ToolSpec(
                name="mcp.demo.add",
                description="MCP-backed add",
                input_schema=EmptyInput.model_json_schema(),
                risk=ToolRisk.READ_ONLY,
                workspace_required=False,
                backend="mcp",
                origin="mcp:demo",
            ),
            input_model=EmptyInput,
            handler=handler,
        )
    )
    service = McpServerExportService(
        McpServerExportRepository(settings.storage.database_path),
        registry,
    )
    with pytest.raises(McpServerExportError) as backend:
        service.export_tool("mcp.demo.add")
    assert backend.value.code == MCP_EXPORT_BACKEND_NOT_SUPPORTED


def test_mcp_server_cli_exports_without_starting_server(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    runner = CliRunner()

    listed = runner.invoke(cli_main.app, ["mcp-server", "exports"])
    exported = runner.invoke(cli_main.app, ["mcp-server", "export", "workspace.info"])
    blocked = runner.invoke(cli_main.app, ["mcp-server", "export", "workspace.patch"])

    assert listed.exit_code == 0
    assert "TOOL\tRISK\tBACKEND\tEXPORTED\tELIGIBLE" in listed.output
    assert exported.exit_code == 0
    assert "exported: workspace.info" in exported.output
    assert blocked.exit_code == 2
    assert MCP_EXPORT_RISK_NOT_SUPPORTED in blocked.output


@pytest.mark.asyncio
async def test_mcp_server_stdio_lists_and_calls_exported_tool(tmp_path):
    settings = _settings(tmp_path)
    workspace = _workspace(settings, tmp_path / "workspace")
    _service(settings).export_tool("workspace.info")

    params = StdioServerParameters(
        command=_python_command(),
        args=[
            "-m",
            "valhalla_ai.cli.main",
            "mcp-server",
            "serve",
            "--workspace",
            workspace.name,
        ],
        env=_stdio_env(settings),
        cwd="/tmp",
    )
    async with Client(stdio_client(params), read_timeout_seconds=10) as client:
        tools = await client.list_tools()
        names = {tool.name for tool in tools.tools}
        assert names == {"workspace.info"}

        result = await client.call_tool("workspace.info", {})
        payload = _json_content(result)

    assert result.is_error is False
    assert payload["status"] == "succeeded"
    assert payload["content"]["workspace"]["canonical_root"] == workspace.canonical_root


@pytest.mark.asyncio
async def test_mcp_server_workspace_read_stays_inside_bound_workspace(tmp_path):
    settings = _settings(tmp_path)
    workspace_root = tmp_path / "workspace"
    workspace = _workspace(settings, workspace_root)
    (workspace_root / "inside.txt").write_text("inside", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("outside", encoding="utf-8")
    _service(settings).export_tool("workspace.read")

    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "valhalla_ai.cli.main",
            "mcp-server",
            "serve",
            "--workspace",
            workspace.workspace_id,
        ],
        env=_stdio_env(settings),
        cwd=tmp_path,
    )
    async with Client(stdio_client(params), read_timeout_seconds=10) as client:
        inside = await client.call_tool("workspace.read", {"path": "inside.txt"})
        outside = await client.call_tool("workspace.read", {"path": "../outside.txt"})

    inside_payload = _json_content(inside)
    outside_payload = _json_content(outside)
    assert inside.is_error is False
    assert inside_payload["content"]["content"] == "inside"
    assert outside.is_error is True
    assert outside_payload["status"] == "failed"
    assert "outside" not in outside.content[0].text
