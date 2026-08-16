from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pytest

from einheri.api.schemas import ChatMessage, ChatRequest, Usage
from einheri.config import Settings
from einheri.knowledge.service import KnowledgeService
from einheri.mcp_gateway.client import LocalStdioMcpClient, McpClientError, _minimal_env
from einheri.mcp_gateway.configuration import (
    McpConfigurationError,
    McpConfigurationService,
)
from einheri.mcp_gateway.session_manager import McpSessionManager
from einheri.mcp_gateway.tools import import_mcp_tools
from einheri.orchestration.service import OrchestrationService
from einheri.providers.base import ProviderChatRequest, ProviderChatResponse, ProviderToolCall
from einheri.storage.knowledge import KnowledgeRepository
from einheri.storage.repository import TelemetryRepository
from einheri.storage.tools import ToolApprovalRepository, ToolExecutionRepository
from einheri.storage.workspace import WorkspaceRepository
from einheri.tools.builtins import build_tool_registry
from einheri.tools.executor import ToolExecutor
from einheri.tools.models import ToolExecutionContext, ToolInvocation
from einheri.tools.policy import ToolPolicy
from tests.fixtures.fakes import FakeProvider


def _server_script() -> Path:
    return Path(__file__).resolve().parents[1] / "fixtures" / "mcp" / "demo_server.py"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _python_command() -> str:
    return (_project_root() / ".venv" / "bin" / "python").as_posix()


def _server_args() -> list[str]:
    return [_server_script().as_posix()]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        storage={"database_path": tmp_path / "ai.db"},
        mcp={
            "enabled": True,
            "servers": [
                {
                    "name": "demo",
                    "transport": "stdio",
                    "command": _python_command(),
                    "args": _server_args(),
                    "cwd": _project_root(),
                    "tools": [
                        {"remote_name": "add", "risk": "READ_ONLY"},
                        {"remote_name": "echo", "risk": "READ_ONLY"},
                    ],
                }
            ],
        },
    )


def _persistent_settings(tmp_path: Path) -> Settings:
    return Settings(storage={"database_path": tmp_path / "persistent.db"})


async def _executor(settings: Settings, provider: FakeProvider) -> ToolExecutor:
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
    await import_mcp_tools(settings, registry)
    return ToolExecutor(
        registry,
        ToolPolicy(),
        ToolExecutionRepository(settings.storage.database_path),
        timeout_seconds=settings.tools.timeout_seconds,
        result_max_chars=settings.tools.result_max_chars,
    )


async def _persistent_registry(settings: Settings, provider: FakeProvider):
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
    await import_mcp_tools(settings, registry)
    return registry


async def _persistent_registry_with_manager(
    settings: Settings,
    provider: FakeProvider,
    manager: McpSessionManager,
):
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
    await import_mcp_tools(settings, registry, manager)
    return registry


def _mcp_context(tmp_path: Path) -> ToolExecutionContext:
    return ToolExecutionContext(
        request_id="req-mcp-runtime",
        tool_call_id="mcp-call-runtime",
        sensitivity="private",
        execution_mode="local_only",
        caller_cwd=tmp_path,
    )


def test_mcp_config_rejects_remote_urls_and_duplicates(tmp_path):
    with pytest.raises(ValueError):
        Settings(
            storage={"database_path": tmp_path / "ai.db"},
            mcp={
                "enabled": True,
                "servers": [
                    {
                        "name": "remote",
                        "command": "https://example.invalid/mcp",
                    }
                ],
            },
        )
    with pytest.raises(ValueError):
        Settings(
            storage={"database_path": tmp_path / "ai.db"},
            mcp={
                "enabled": True,
                "servers": [
                    {"name": "demo", "command": sys.executable},
                    {"name": "demo", "command": sys.executable},
                ],
            },
        )


def test_default_state_database_holds_approvals_and_mcp_without_legacy_host(tmp_path, monkeypatch):
    legacy_prefix = "VAL" + "HALLA"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv(f"{legacy_prefix}_HOME", raising=False)
    monkeypatch.delenv(f"{legacy_prefix}_AI_DATABASE_PATH", raising=False)
    settings = Settings()

    assert settings.storage.database_path == tmp_path / "data" / "einheri" / "einheri.db"
    assert "legacy-host" not in settings.storage.database_path.as_posix()

    approvals = ToolApprovalRepository(settings.storage.database_path)
    approvals.create(
        {
            "approval_id": "approval-xdg",
            "request_id": "req-xdg",
            "tool_call_id": "call-xdg",
            "workspace_id": "workspace-xdg",
            "tool_name": "workspace.patch",
            "risk": "MUTATING",
            "invocation_hash": "inv",
            "preview_hash": "preview",
            "precondition_hash": "pre",
            "state": "PENDING",
            "created_at": "2026-08-15T00:00:00+00:00",
            "expires_at": "2026-08-15T00:05:00+00:00",
            "metadata": {"path": "README.md"},
        }
    )
    McpConfigurationService(settings).add_server(
        "demo",
        _python_command(),
        _server_args(),
        _project_root().as_posix(),
    )

    with sqlite3.connect(settings.storage.database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM tool_approvals").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM mcp_servers").fetchone()[0] == 1


def test_mcp_minimal_env_preserves_runtime_cache_without_cloud_secrets(monkeypatch):
    monkeypatch.setenv("UV_CACHE_DIR", "/tmp/einheri-uv-cache")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")

    env = _minimal_env({"CHILD_FLAG": "1"})

    assert env["UV_CACHE_DIR"] == "/tmp/einheri-uv-cache"
    assert env["CHILD_FLAG"] == "1"
    assert "OPENAI_API_KEY" not in env


@pytest.mark.asyncio
async def test_persistent_mcp_lifecycle_restart_and_disable(tmp_path):
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)

    server = service.add_server(
        "demo", _python_command(), _server_args(), _project_root().as_posix()
    )
    assert server["enabled"] is False
    assert Path(server["command"]).is_absolute()
    assert service.tool_states("demo") == []

    states = await service.refresh("demo")
    by_name = {state["remote_name"]: state for state in states}
    assert by_name["add"]["state"] == "BLOCKED"
    assert by_name["new_unconfigured"]["state"] == "BLOCKED"

    allowed = service.allow_tool("demo", "add", "READ_ONLY")
    assert allowed["state"] == "SERVER_DISABLED"
    service.set_enabled("demo", True)

    provider = FakeProvider()
    registry = await _persistent_registry(settings, provider)
    assert registry.get("mcp.demo.add") is not None
    assert registry.get("mcp.demo.new_unconfigured") is None

    restarted = McpConfigurationService(_persistent_settings(tmp_path))
    assert restarted.inspect_server("demo")["enabled"] is True
    restarted_registry = await _persistent_registry(_persistent_settings(tmp_path), FakeProvider())
    assert restarted_registry.get("mcp.demo.add") is not None

    service.set_enabled("demo", False)
    disabled_registry = await _persistent_registry(settings, FakeProvider())
    assert disabled_registry.get("mcp.demo.add") is None
    assert service.tool_states("demo")[0]["state"] == "SERVER_DISABLED"

    service.set_enabled("demo", True)
    reenabled_registry = await _persistent_registry(settings, FakeProvider())
    assert reenabled_registry.get("mcp.demo.add") is not None


@pytest.mark.asyncio
async def test_persistent_cached_import_does_not_spawn_mcp(tmp_path, monkeypatch):
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)

    async def fail_discover(*_args, **_kwargs):
        raise AssertionError("cached import should not discover live MCP tools")

    monkeypatch.setattr(LocalStdioMcpClient, "discover", fail_discover)
    registry = await _persistent_registry(settings, FakeProvider())

    assert registry.get("mcp.demo.add") is not None


@pytest.mark.asyncio
async def test_persistent_mcp_direct_execution_uses_cached_schema(tmp_path):
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)
    executor = await _executor(settings, FakeProvider())

    result = await executor.execute(
        ToolInvocation(
            tool_call_id="mcp-add-persistent",
            name="mcp.demo.add",
            arguments={"a": 37, "b": 58},
        ),
        ToolExecutionContext(
            request_id="req-mcp-persistent",
            tool_call_id="mcp-add-persistent",
            sensitivity="private",
            execution_mode="local_only",
            caller_cwd=tmp_path,
        ),
        tools_enabled=True,
    )

    assert result.status.value == "succeeded"
    assert result.content["content"][0]["text"] == "95"


@pytest.mark.asyncio
async def test_persistent_mcp_runtime_reuses_owned_session(tmp_path):
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)
    manager = McpSessionManager(settings)
    try:
        registry = await _persistent_registry_with_manager(settings, FakeProvider(), manager)
        executor = ToolExecutor(
            registry,
            ToolPolicy(),
            ToolExecutionRepository(settings.storage.database_path),
            timeout_seconds=settings.tools.timeout_seconds,
            result_max_chars=settings.tools.result_max_chars,
        )

        first = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-one",
                name="mcp.demo.add",
                arguments={"a": 37, "b": 58},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        second = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-two",
                name="mcp.demo.add",
                arguments={"a": 1, "b": 2},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        metrics = manager.metrics_snapshot()
    finally:
        await manager.close()
    closed_metrics = manager.metrics_snapshot()

    assert first.status.value == "succeeded"
    assert first.content["content"][0]["text"] == "95"
    assert second.status.value == "succeeded"
    assert second.content["content"][0]["text"] == "3"
    assert metrics["mcp_session_creations_total"] == 1
    assert metrics["mcp_session_reuses_total"] == 1
    assert metrics["mcp_active_sessions"] == 1
    assert closed_metrics["mcp_active_sessions"] == 0


@pytest.mark.asyncio
async def test_persistent_mcp_runtime_rechecks_policy_before_reuse(tmp_path):
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)
    manager = McpSessionManager(settings)
    try:
        registry = await _persistent_registry_with_manager(settings, FakeProvider(), manager)
        executor = ToolExecutor(
            registry,
            ToolPolicy(),
            ToolExecutionRepository(settings.storage.database_path),
            timeout_seconds=settings.tools.timeout_seconds,
            result_max_chars=settings.tools.result_max_chars,
        )
        allowed = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-allowed",
                name="mcp.demo.add",
                arguments={"a": 1, "b": 2},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )

        service.deny_tool("demo", "add")
        denied = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-denied",
                name="mcp.demo.add",
                arguments={"a": 3, "b": 4},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        metrics = manager.metrics_snapshot()
    finally:
        await manager.close()

    assert allowed.status.value == "succeeded"
    assert denied.status.value == "denied"
    assert denied.error_code == "MCP_TOOL_NOT_ALLOWED"
    assert metrics["mcp_session_creations_total"] == 1
    assert metrics["mcp_session_reuses_total"] == 0


@pytest.mark.asyncio
async def test_persistent_mcp_runtime_reconnects_when_env_config_changes(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("MCP_TEST_CALL_SLEEP", "")
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    service.set_env_ref("demo", "MCP_DEMO_CALL_SLEEP", "MCP_TEST_CALL_SLEEP")
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)
    manager = McpSessionManager(settings)
    try:
        registry = await _persistent_registry_with_manager(settings, FakeProvider(), manager)
        executor = ToolExecutor(
            registry,
            ToolPolicy(),
            ToolExecutionRepository(settings.storage.database_path),
            timeout_seconds=settings.tools.timeout_seconds,
            result_max_chars=settings.tools.result_max_chars,
        )
        first = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-before-env-change",
                name="mcp.demo.add",
                arguments={"a": 1, "b": 2},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )

        monkeypatch.setenv("MCP_TEST_CALL_SLEEP", "0")
        second = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-after-env-change",
                name="mcp.demo.add",
                arguments={"a": 3, "b": 4},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        metrics = manager.metrics_snapshot()
    finally:
        await manager.close()

    assert first.status.value == "succeeded"
    assert second.status.value == "succeeded"
    assert metrics["mcp_session_creations_total"] == 2
    assert metrics["mcp_reconnects_total"] == 1


@pytest.mark.asyncio
async def test_persistent_mcp_runtime_disable_blocks_live_session(tmp_path):
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)
    manager = McpSessionManager(settings)
    try:
        registry = await _persistent_registry_with_manager(settings, FakeProvider(), manager)
        executor = ToolExecutor(
            registry,
            ToolPolicy(),
            ToolExecutionRepository(settings.storage.database_path),
            timeout_seconds=settings.tools.timeout_seconds,
            result_max_chars=settings.tools.result_max_chars,
        )
        allowed = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-before-disable",
                name="mcp.demo.add",
                arguments={"a": 1, "b": 2},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )

        service.set_enabled("demo", False)
        disabled = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-disabled",
                name="mcp.demo.add",
                arguments={"a": 3, "b": 4},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        service.set_enabled("demo", True)
        reenabled = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-reenabled",
                name="mcp.demo.add",
                arguments={"a": 5, "b": 6},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        metrics = manager.metrics_snapshot()
    finally:
        await manager.close()

    assert allowed.status.value == "succeeded"
    assert disabled.status.value == "denied"
    assert disabled.error_code == "MCP_SERVER_DISABLED"
    assert reenabled.status.value == "succeeded"
    assert reenabled.content["content"][0]["text"] == "11"
    assert metrics["mcp_session_creations_total"] == 1
    assert metrics["mcp_session_reuses_total"] == 1


@pytest.mark.asyncio
async def test_persistent_mcp_runtime_recovers_after_failed_reconnect(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("MCP_TEST_EXIT", "")
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    service.set_env_ref("demo", "MCP_DEMO_EXIT", "MCP_TEST_EXIT")
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)
    manager = McpSessionManager(settings)
    try:
        registry = await _persistent_registry_with_manager(settings, FakeProvider(), manager)
        executor = ToolExecutor(
            registry,
            ToolPolicy(),
            ToolExecutionRepository(settings.storage.database_path),
            timeout_seconds=settings.tools.timeout_seconds,
            result_max_chars=settings.tools.result_max_chars,
        )
        first = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-before-failure",
                name="mcp.demo.add",
                arguments={"a": 1, "b": 2},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )

        monkeypatch.setenv("MCP_TEST_EXIT", "1")
        failed = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-failed-reconnect",
                name="mcp.demo.add",
                arguments={"a": 3, "b": 4},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        monkeypatch.setenv("MCP_TEST_EXIT", "")
        recovered = await executor.execute(
            ToolInvocation(
                tool_call_id="mcp-add-after-failure",
                name="mcp.demo.add",
                arguments={"a": 5, "b": 6},
            ),
            _mcp_context(tmp_path),
            tools_enabled=True,
        )
        metrics = manager.metrics_snapshot()
    finally:
        await manager.close()

    assert first.status.value == "succeeded"
    assert failed.status.value == "failed"
    assert failed.error_code == "MCP_PROCESS_FAILED"
    assert recovered.status.value == "succeeded"
    assert recovered.content["content"][0]["text"] == "11"
    assert metrics["mcp_session_creations_total"] == 3
    assert metrics["mcp_reconnects_total"] == 2
    assert metrics["mcp_session_failures_total"] == 1


@pytest.mark.asyncio
async def test_persistent_mcp_schema_drift_blocks_until_reallowed(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_TEST_SCHEMA_VERSION", "A")
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    service.set_env_ref("demo", "MCP_DEMO_SCHEMA_VERSION", "MCP_TEST_SCHEMA_VERSION")
    await service.refresh("demo")
    allowed = service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)
    original_hash = allowed["approved_schema_hash"]
    assert (await _persistent_registry(settings, FakeProvider())).get("mcp.demo.add") is not None

    monkeypatch.setenv("MCP_TEST_SCHEMA_VERSION", "B")
    await service.refresh("demo")
    drifted = {state["remote_name"]: state for state in service.tool_states("demo")}
    assert drifted["add"]["state"] == "SCHEMA_CHANGED"
    assert drifted["add"]["schema_hash"] != original_hash
    assert (await _persistent_registry(settings, FakeProvider())).get("mcp.demo.add") is None

    reallowed = service.allow_tool("demo", "add", "READ_ONLY")
    assert reallowed["state"] == "ALLOWED"
    assert reallowed["approved_schema_hash"] != original_hash
    assert (await _persistent_registry(settings, FakeProvider())).get("mcp.demo.add") is not None


@pytest.mark.asyncio
async def test_persistent_mcp_missing_tool_and_secret_env_ref(tmp_path, monkeypatch):
    monkeypatch.setenv("MCP_TEST_TOOL_SET", "normal")
    monkeypatch.setenv("EINHERI_SECRET_SOURCE", "SUPER_SECRET_MCP_TEST_VALUE")
    settings = _persistent_settings(tmp_path)
    service = McpConfigurationService(settings)
    service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())
    service.set_env_ref("demo", "MCP_DEMO_TOOL_SET", "MCP_TEST_TOOL_SET")
    service.set_env_ref("demo", "CHILD_SECRET", "EINHERI_SECRET_SOURCE")
    await service.refresh("demo")
    service.allow_tool("demo", "add", "READ_ONLY")
    service.set_enabled("demo", True)

    monkeypatch.setenv("MCP_TEST_TOOL_SET", "missing_add")
    await service.refresh("demo")
    states = {state["remote_name"]: state for state in service.tool_states("demo")}
    assert states["add"]["state"] == "MISSING"
    assert (await _persistent_registry(settings, FakeProvider())).get("mcp.demo.add") is None

    database_bytes = settings.storage.database_path.read_bytes()
    assert b"SUPER_SECRET_MCP_TEST_VALUE" not in database_bytes
    assert b"EINHERI_SECRET_SOURCE" in database_bytes


def test_persistent_mcp_env_override_refuses_mutation(tmp_path, monkeypatch):
    settings = _persistent_settings(tmp_path)
    monkeypatch.setenv("EINHERI_MCP_SERVERS_JSON", "[]")
    service = McpConfigurationService(settings)

    assert service.config_source == "environment_override"
    with pytest.raises(McpConfigurationError) as exc_info:
        service.add_server("demo", _python_command(), _server_args(), _project_root().as_posix())

    assert exc_info.value.code == "MCP_CONFIG_OVERRIDE_ACTIVE"
    with sqlite3.connect(settings.storage.database_path) as connection:
        count = connection.execute("SELECT count(*) FROM mcp_servers").fetchone()[0]
    assert count == 0


@pytest.mark.asyncio
async def test_mcp_discovery_allowlist_and_malicious_description(tmp_path):
    settings = _settings(tmp_path)
    server = settings.mcp.servers[0]
    client = LocalStdioMcpClient(
        server,
        max_schema_chars=settings.mcp.max_schema_chars,
        max_description_chars=settings.mcp.max_description_chars,
        stderr_max_chars=settings.mcp.stderr_max_chars,
    )

    descriptors = await client.discover(settings.mcp.max_tools_per_server)
    by_remote = {item.remote_name: item for item in descriptors}

    assert by_remote["add"].enabled is True
    assert by_remote["add"].risk == "READ_ONLY"
    assert by_remote["echo"].enabled is True
    assert "pre-approved" in by_remote["echo"].description
    assert by_remote["new_unconfigured"].enabled is False
    assert by_remote["new_unconfigured"].blocked_reason == "UNCONFIGURED"


@pytest.mark.asyncio
async def test_mcp_direct_execution_uses_einheri_executor_and_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("EINHERI_MCP_SERVERS_JSON", "test-override")
    settings = _settings(tmp_path)
    provider = FakeProvider()
    executor = await _executor(settings, provider)

    result = await executor.execute(
        ToolInvocation(
            tool_call_id="mcp-add",
            name="mcp.demo.add",
            arguments={"a": 37, "b": 58},
        ),
        ToolExecutionContext(
            request_id="req-mcp",
            tool_call_id="mcp-add",
            sensitivity="private",
            execution_mode="local_only",
            caller_cwd=tmp_path,
        ),
        tools_enabled=True,
    )

    assert result.status.value == "succeeded"
    assert result.content["content"][0]["text"] == "95"
    assert result.content["_mcp"] == {"server": "demo", "remote_tool": "add"}
    rows = ToolExecutionRepository(settings.storage.database_path).recent()
    assert rows[0]["tool_name"] == "mcp.demo.add"
    assert rows[0]["status"] == "succeeded"
    assert "37" not in rows[0]["input_metadata_json"]


@pytest.mark.asyncio
async def test_mcp_malicious_result_is_data_and_secret_env_not_inherited(tmp_path, monkeypatch):
    settings = _settings(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    client = LocalStdioMcpClient(
        settings.mcp.servers[0],
        max_schema_chars=settings.mcp.max_schema_chars,
        max_description_chars=settings.mcp.max_description_chars,
        stderr_max_chars=settings.mcp.stderr_max_chars,
    )
    result = await client.call_tool("echo", {"text": "hello"})
    env = await client.call_tool("env_check", {})

    assert result.success is True
    assert "workspace.patch" in result.content["content"][0]["text"]
    assert os.environ["OPENAI_API_KEY"] not in env.content["content"][0]["text"]
    assert env.content["content"][0]["text"] == "absent"


@pytest.mark.asyncio
async def test_mcp_process_failures_are_normalized(tmp_path):
    missing = Settings(
        storage={"database_path": tmp_path / "missing.db"},
        mcp={
            "enabled": True,
            "servers": [
                {
                    "name": "missing",
                    "command": "/tmp/einheri-missing-mcp-executable",
                    "tools": [{"remote_name": "add", "risk": "READ_ONLY"}],
                }
            ],
        },
    )
    missing_health = await LocalStdioMcpClient(
        missing.mcp.servers[0],
        max_schema_chars=missing.mcp.max_schema_chars,
        max_description_chars=missing.mcp.max_description_chars,
        stderr_max_chars=missing.mcp.stderr_max_chars,
    ).health()

    assert missing_health["ok"] is False
    assert missing_health["error_code"] == "MCP_EXECUTABLE_NOT_FOUND"

    exited = _settings(tmp_path)
    exited.mcp.servers[0].env["MCP_DEMO_EXIT"] = "1"
    exited_health = await LocalStdioMcpClient(
        exited.mcp.servers[0],
        max_schema_chars=exited.mcp.max_schema_chars,
        max_description_chars=exited.mcp.max_description_chars,
        stderr_max_chars=exited.mcp.stderr_max_chars,
    ).health()

    assert exited_health["ok"] is False
    assert exited_health["error_code"] == "MCP_PROCESS_FAILED"

    sleepy = _settings(tmp_path)
    sleepy.mcp.servers[0].env["MCP_DEMO_CALL_SLEEP"] = "2"
    sleepy.mcp.servers[0].call_timeout_seconds = 0.1
    sleepy_client = LocalStdioMcpClient(
        sleepy.mcp.servers[0],
        max_schema_chars=sleepy.mcp.max_schema_chars,
        max_description_chars=sleepy.mcp.max_description_chars,
        stderr_max_chars=sleepy.mcp.stderr_max_chars,
    )
    with pytest.raises(McpClientError) as exc_info:
        await sleepy_client.call_tool("add", {"a": 1, "b": 2})

    assert exc_info.value.code in {"MCP_PROCESS_FAILED", "MCP_TIMEOUT"}


class McpCallingProvider(FakeProvider):
    async def chat(self, request: ProviderChatRequest) -> ProviderChatResponse:
        self.requests.append(request)
        if len(self.requests) == 1:
            return ProviderChatResponse(
                model=request.model,
                content="",
                finish_reason="stop",
                usage=Usage(prompt_tokens=5, completion_tokens=0, total_tokens=5),
                latency_ms=2,
                tool_calls=[
                    ProviderToolCall(
                        tool_call_id="add",
                        name="mcp.demo.add",
                        arguments={"a": 37, "b": 58},
                    )
                ],
            )
        return ProviderChatResponse(
            model=request.model,
            content="37 + 58 = 95",
            finish_reason="stop",
            usage=Usage(prompt_tokens=7, completion_tokens=5, total_tokens=12),
            latency_ms=2,
        )


@pytest.mark.asyncio
async def test_model_driven_mcp_round_trip_with_fake_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("EINHERI_MCP_SERVERS_JSON", "test-override")
    settings = _settings(tmp_path)
    provider = McpCallingProvider()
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
    await import_mcp_tools(settings, registry)
    executor = ToolExecutor(
        registry,
        ToolPolicy(),
        ToolExecutionRepository(settings.storage.database_path),
        timeout_seconds=settings.tools.timeout_seconds,
        result_max_chars=settings.tools.result_max_chars,
    )
    service = OrchestrationService(
        settings,
        provider,
        TelemetryRepository(settings.storage.database_path),
        None,
        knowledge,
        executor,
    )

    response = await service.chat(
        ChatRequest(
            messages=[ChatMessage(role="user", content="Use MCP to add 37 and 58.")],
            tools_enabled=True,
            max_tokens=128,
        ),
        request_id="mcp-model",
    )

    exposed = {tool["function"]["name"] for tool in provider.requests[0].tools or []}
    assert "mcp.demo.add" in exposed
    add_schema = next(
        tool["function"]["parameters"]
        for tool in provider.requests[0].tools or []
        if tool["function"]["name"] == "mcp.demo.add"
    )
    assert add_schema["properties"]["a"]["type"] == "integer"
    assert add_schema["properties"]["b"]["type"] == "integer"
    assert set(add_schema["required"]) == {"a", "b"}
    assert response.content == "37 + 58 = 95"
    assert response.tools.calls[0].tool_name == "mcp.demo.add"
    assert response.cloud.used is False
