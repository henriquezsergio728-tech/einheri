from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from pydantic import BaseModel
from typer.testing import CliRunner

from tests.fixtures.fakes import FakeProvider
from valhalla_ai.cli import main as cli_main
from valhalla_ai.config import Settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.mcp_server.auth import sign_test_jwt
from valhalla_ai.mcp_server.exports import McpServerExportError, McpServerExportService
from valhalla_ai.mcp_server.models import (
    MCP_EXPORT_BACKEND_NOT_SUPPORTED,
    MCP_EXPORT_RISK_NOT_SUPPORTED,
)
from valhalla_ai.mcp_server.server import McpServerHttpConfigError, validate_http_bind
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.mcp_server import McpServerExportRepository
from valhalla_ai.storage.tools import ToolExecutionRepository
from valhalla_ai.storage.workspace import WorkspaceRepository
from valhalla_ai.tools.builtins import build_tool_registry
from valhalla_ai.tools.models import ToolDefinition, ToolRisk, ToolSpec
from valhalla_ai.tools.registry import ToolRegistry


def _settings(tmp_path: Path) -> Settings:
    return Settings(storage={"database_path": tmp_path / "ai.db"})


def _http_settings(tmp_path: Path, port: int, secret_env: str = "MCP_TEST_SECRET") -> Settings:
    return Settings(
        storage={"database_path": tmp_path / "ai.db"},
        mcp_server_auth={
            "enabled": True,
            "issuer_url": "http://auth.test.local",
            "resource_url": f"http://127.0.0.1:{port}/mcp",
            "required_scopes": ["mcp:read"],
            "jwt_hs256_secret_env": secret_env,
            "allowed_origins": [f"http://127.0.0.1:{port}", "http://localhost:*"],
            "allowed_hosts": ["127.0.0.1:*", "localhost:*"],
            "max_request_body_bytes": 4096,
            "max_concurrent_tool_calls": 4,
        },
    )


def _workspace(settings: Settings, root: Path):
    root.mkdir()
    collection = KnowledgeRepository(settings.storage.database_path).create_collection("phase5a")
    return WorkspaceRepository(settings.storage.database_path).create_workspace(
        name="phase5a",
        canonical_root=root,
        collection_id=collection.collection_id,
    )


def _git_workspace(settings: Settings, root: Path):
    workspace = _workspace(settings, root)
    (root / "README.md").write_text("phase5b\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "add", "README.md"], cwd=root, check=True, capture_output=True, text=True
    )
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "user.name=Tester",
            "commit",
            "-m",
            "init",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return workspace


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


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _token(
    settings: Settings,
    secret: str,
    *,
    scopes: list[str] | None = None,
    audience: str | None = None,
    expires_in: int = 300,
) -> str:
    auth = settings.mcp_server_auth
    assert auth.issuer_url is not None
    assert auth.resource_url is not None
    return sign_test_jwt(
        secret=secret,
        issuer=str(auth.issuer_url),
        audience=audience or str(auth.resource_url),
        scopes=scopes if scopes is not None else ["mcp:read"],
        expires_in=expires_in,
        subject="phase5b-subject",
        client_id="phase5b-client",
    )


def _start_http_server(settings: Settings, workspace, port: int, secret: str) -> subprocess.Popen:
    env = _stdio_env(settings)
    env["MCP_TEST_SECRET"] = secret
    auth = settings.mcp_server_auth
    env["VALHALLA_AI_MCP_SERVER_AUTH_ENABLED"] = str(auth.enabled).lower()
    if auth.issuer_url:
        env["VALHALLA_AI_MCP_SERVER_ISSUER_URL"] = str(auth.issuer_url)
    if auth.resource_url:
        env["VALHALLA_AI_MCP_SERVER_RESOURCE_URL"] = str(auth.resource_url)
    env["VALHALLA_AI_MCP_SERVER_REQUIRED_SCOPES"] = ",".join(auth.required_scopes)
    if auth.jwt_hs256_secret_env:
        env["VALHALLA_AI_MCP_SERVER_JWT_HS256_SECRET_ENV"] = auth.jwt_hs256_secret_env
    env["VALHALLA_AI_MCP_SERVER_ALLOWED_ORIGINS"] = ",".join(auth.allowed_origins)
    env["VALHALLA_AI_MCP_SERVER_ALLOWED_HOSTS"] = ",".join(auth.allowed_hosts)
    env["VALHALLA_AI_MCP_SERVER_MAX_BODY_BYTES"] = str(auth.max_request_body_bytes)
    env["VALHALLA_AI_MCP_SERVER_MAX_CONCURRENT_TOOL_CALLS"] = str(auth.max_concurrent_tool_calls)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "valhalla_ai.cli.main",
            "mcp-server",
            "serve-http",
            "--workspace",
            workspace.name,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=_project_root(),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_http_ready(port, process)
    return process


def _wait_http_ready(port: int, process: subprocess.Popen) -> None:
    deadline = time.time() + 10
    while time.time() < deadline:
        if process.poll() is not None:
            stderr = process.stderr.read() if process.stderr else ""
            raise AssertionError(f"server exited early: {stderr}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except Exception:
            time.sleep(0.05)
    raise AssertionError("HTTP MCP server did not become ready")


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


async def _http_call(url: str, token: str, tool_name: str, arguments: dict[str, Any] | None = None):
    headers = {
        "Authorization": f"Bearer {token}",
        "Origin": url.rsplit("/mcp", 1)[0],
    }
    async with (
        create_mcp_http_client(headers=headers) as http_client,
        Client(
            streamable_http_client(url, http_client=http_client),
            read_timeout_seconds=10,
        ) as client,
    ):
        return await client.call_tool(tool_name, arguments or {})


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
    workspace = _git_workspace(settings, tmp_path / "workspace")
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


def test_mcp_server_http_remote_bind_guard(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    with pytest.raises(McpServerHttpConfigError) as no_auth:
        validate_http_bind(settings, "0.0.0.0", allow_remote=False)
    assert str(no_auth.value) == "MCP_SERVER_REMOTE_BIND_REQUIRES_AUTH"

    port = 8765
    auth_settings = _http_settings(tmp_path, port)
    monkeypatch.setenv("MCP_TEST_SECRET", "secret")
    with pytest.raises(McpServerHttpConfigError) as no_ack:
        validate_http_bind(auth_settings, "0.0.0.0", allow_remote=False)
    assert str(no_ack.value) == "MCP_SERVER_REMOTE_BIND_REQUIRES_ALLOW_REMOTE"

    validate_http_bind(auth_settings, "0.0.0.0", allow_remote=True)
    validate_http_bind(settings, "127.0.0.1", allow_remote=False)


@pytest.mark.asyncio
async def test_mcp_server_streamable_http_auth_and_tool_calls(tmp_path):
    port = _free_port()
    secret = "phase5b-secret"
    settings = _http_settings(tmp_path, port)
    workspace = _git_workspace(settings, tmp_path / "workspace")
    service = _service(settings)
    service.export_tool("system.capabilities")
    service.export_tool("workspace.info")
    service.export_tool("git.status")
    process = _start_http_server(settings, workspace, port, secret)
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        async with create_mcp_http_client() as http_client:
            metadata = await http_client.get(
                f"http://127.0.0.1:{port}/.well-known/oauth-protected-resource/mcp",
                headers={"Host": f"127.0.0.1:{port}"},
            )
        assert metadata.status_code == 200
        body = metadata.json()
        assert body["resource"] == url
        assert body["authorization_servers"] == ["http://auth.test.local/"]
        assert body["scopes_supported"] == ["mcp:read"]

        async with create_mcp_http_client() as http_client:
            missing = await http_client.post(
                url,
                headers={
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
        assert missing.status_code == 401
        assert "www-authenticate" in missing.headers

        valid = _token(settings, secret)
        headers = {
            "Authorization": f"Bearer {valid}",
            "Origin": f"http://127.0.0.1:{port}",
        }
        async with (
            create_mcp_http_client(headers=headers) as http_client,
            Client(
                streamable_http_client(url, http_client=http_client),
                read_timeout_seconds=10,
            ) as client,
        ):
            tools = await client.list_tools()
            names = {tool.name for tool in tools.tools}
            assert names == {"git.status", "system.capabilities", "workspace.info"}
            assert "workspace.patch" not in names
            assert not any(name.startswith("mcp.") for name in names)
            workspace_info = await client.call_tool("workspace.info", {})
            git_status = await client.call_tool("git.status", {})
            capabilities = await client.call_tool("system.capabilities", {})

        assert workspace_info.is_error is False
        assert git_status.is_error is False
        assert capabilities.is_error is False
        assert _json_content(workspace_info)["content"]["workspace"]["canonical_root"] == (
            workspace.canonical_root
        )
    finally:
        _stop_process(process)


@pytest.mark.asyncio
async def test_mcp_server_streamable_http_auth_failures_and_origin(tmp_path):
    port = _free_port()
    secret = "phase5b-secret"
    settings = _http_settings(tmp_path, port)
    workspace = _git_workspace(settings, tmp_path / "workspace")
    _service(settings).export_tool("workspace.info")
    process = _start_http_server(settings, workspace, port, secret)
    url = f"http://127.0.0.1:{port}/mcp"
    try:
        async with create_mcp_http_client() as http_client:
            invalid = await http_client.post(
                url,
                headers={
                    "Authorization": "Bearer invalid-token",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            expired = await http_client.post(
                url,
                headers={
                    "Authorization": f"Bearer {_token(settings, secret, expires_in=-1)}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            wrong_audience = await http_client.post(
                url,
                headers={
                    "Authorization": (
                        f"Bearer {_token(settings, secret, audience='http://other.test/mcp')}"
                    ),
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            missing_scope = await http_client.post(
                url,
                headers={
                    "Authorization": f"Bearer {_token(settings, secret, scopes=['other'])}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            bad_origin = await http_client.post(
                url,
                headers={
                    "Authorization": f"Bearer {_token(settings, secret)}",
                    "Origin": "http://evil.example",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            bad_host = await http_client.post(
                url,
                headers={
                    "Authorization": f"Bearer {_token(settings, secret)}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Host": "evil.example",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
        assert invalid.status_code == 401
        assert expired.status_code == 401
        assert wrong_audience.status_code == 401
        assert missing_scope.status_code == 403
        assert bad_origin.status_code == 403
        assert bad_host.status_code == 421

        rows = ToolExecutionRepository(settings.storage.database_path).recent(10)
        assert not any(row["status"] == "succeeded" for row in rows)
    finally:
        _stop_process(process)


@pytest.mark.asyncio
async def test_mcp_server_streamable_http_identity_audit_and_no_token_persistence(tmp_path):
    port = _free_port()
    secret = "phase5b-secret"
    settings = _http_settings(tmp_path, port)
    workspace = _workspace(settings, tmp_path / "workspace")
    _service(settings).export_tool("workspace.info")
    process = _start_http_server(settings, workspace, port, secret)
    url = f"http://127.0.0.1:{port}/mcp"
    token = _token(settings, secret)
    try:
        result = await _http_call(url, token, "workspace.info")
        assert result.is_error is False
        rows = ToolExecutionRepository(settings.storage.database_path).recent(1)
        metadata = json.loads(rows[0]["input_metadata_json"])
        assert metadata["caller"] == "mcp_server"
        assert metadata["transport"] == "streamable_http"
        assert metadata["authenticated"] is True
        identity = metadata["client_identity"]
        assert identity["client_id"] == "phase5b-client"
        assert identity["scopes"] == ["mcp:read"]
        dumped = json.dumps(rows)
        assert token not in dumped
        assert "Authorization" not in dumped
        assert "Bearer" not in dumped
        assert "phase5b-subject" not in dumped
    finally:
        _stop_process(process)


@pytest.mark.asyncio
async def test_mcp_server_streamable_http_request_bound_and_concurrency(tmp_path):
    port = _free_port()
    secret = "phase5b-secret"
    settings = _http_settings(tmp_path, port)
    workspace = _workspace(settings, tmp_path / "workspace")
    _service(settings).export_tool("workspace.info")
    process = _start_http_server(settings, workspace, port, secret)
    url = f"http://127.0.0.1:{port}/mcp"
    token = _token(settings, secret)
    try:
        async with create_mcp_http_client() as http_client:
            oversized = await http_client.post(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Content-Type": "application/json",
                },
                content=b"{" + (b'"x":' + b'"' + b"a" * 5000 + b'"') + b"}",
            )
        assert oversized.status_code == 413

        results = await asyncio.gather(
            *[_http_call(url, token, "workspace.info") for _ in range(4)]
        )
        assert all(result.is_error is False for result in results)
        roots = {
            _json_content(result)["content"]["workspace"]["canonical_root"] for result in results
        }
        assert roots == {workspace.canonical_root}
    finally:
        _stop_process(process)


@pytest.mark.asyncio
async def test_mcp_server_stdio_and_http_parity(tmp_path):
    port = _free_port()
    secret = "phase5b-secret"
    settings = _http_settings(tmp_path, port)
    workspace = _git_workspace(settings, tmp_path / "workspace")
    service = _service(settings)
    service.export_tool("workspace.info")
    service.export_tool("git.status")
    http_process = _start_http_server(settings, workspace, port, secret)
    stdio_params = StdioServerParameters(
        command=sys.executable,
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
    url = f"http://127.0.0.1:{port}/mcp"
    token = _token(settings, secret)
    try:
        async with Client(stdio_client(stdio_params), read_timeout_seconds=10) as stdio:
            stdio_workspace = await stdio.call_tool("workspace.info", {})
            stdio_git = await stdio.call_tool("git.status", {})
        http_workspace = await _http_call(url, token, "workspace.info")
        http_git = await _http_call(url, token, "git.status")

        assert _json_content(stdio_workspace)["content"] == _json_content(http_workspace)["content"]
        assert (
            _json_content(stdio_git)["content"]["branch"]
            == _json_content(http_git)["content"]["branch"]
        )
    finally:
        _stop_process(http_process)
