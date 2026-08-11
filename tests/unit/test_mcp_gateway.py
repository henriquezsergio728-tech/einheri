from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path

import pytest

from tests.fixtures.fakes import FakeProvider
from valhalla_ai.api.schemas import ChatMessage, ChatRequest, Usage
from valhalla_ai.config import Settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.mcp_gateway.client import LocalStdioMcpClient, McpClientError
from valhalla_ai.mcp_gateway.tools import import_mcp_tools
from valhalla_ai.orchestration.service import OrchestrationService
from valhalla_ai.providers.base import ProviderChatRequest, ProviderChatResponse, ProviderToolCall
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.repository import TelemetryRepository
from valhalla_ai.storage.tools import ToolExecutionRepository
from valhalla_ai.storage.workspace import WorkspaceRepository
from valhalla_ai.tools.builtins import build_tool_registry
from valhalla_ai.tools.executor import ToolExecutor
from valhalla_ai.tools.models import ToolExecutionContext, ToolInvocation
from valhalla_ai.tools.policy import ToolPolicy


def _server_script() -> Path:
    return Path(__file__).resolve().parents[1] / "fixtures" / "mcp" / "demo_server.py"


def _python_command() -> str:
    candidate = Path(sys.prefix) / "bin" / "python3"
    if candidate.exists():
        return candidate.as_posix()
    return sys.executable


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
                    "args": [_server_script().as_posix()],
                    "env": {"PYTHONPATH": sysconfig.get_paths()["purelib"]},
                    "tools": [
                        {"remote_name": "add", "risk": "READ_ONLY"},
                        {"remote_name": "echo", "risk": "READ_ONLY"},
                    ],
                }
            ],
        },
    )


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
async def test_mcp_direct_execution_uses_valhalla_executor_and_audit(tmp_path):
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
                    "command": "/tmp/valhalla-missing-mcp-executable",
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
async def test_model_driven_mcp_round_trip_with_fake_provider(tmp_path):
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
