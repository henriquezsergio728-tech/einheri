from __future__ import annotations

import asyncio
import importlib
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from valhalla_ai.config import Settings
from valhalla_ai.mcp_gateway.configuration import McpConfigurationService
from valhalla_ai.mcp_server.authorization import McpClientAuthorizationService
from valhalla_ai.mcp_server.exports import McpServerExportError, McpServerExportService
from valhalla_ai.mcp_server.models import (
    MCP_EXPORT_BACKEND_NOT_SUPPORTED,
    MCP_EXPORT_RISK_NOT_SUPPORTED,
)
from valhalla_ai.storage.database import connect, initialize
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.mcp_server import (
    McpServerExportRepository,
    McpServerGrantRepository,
    McpServerPrincipalRepository,
)
from valhalla_ai.storage.tools import ToolApprovalRepository, ToolExecutionRepository
from valhalla_ai.storage.workspace import WorkspaceRepository
from valhalla_ai.tools.executor import ToolExecutor
from valhalla_ai.tools.models import (
    ApprovalState,
    ToolDefinition,
    ToolExecutionContext,
    ToolInvocation,
    ToolPermission,
    ToolRisk,
    ToolSpec,
)
from valhalla_ai.tools.policy import ToolPolicy
from valhalla_ai.tools.registry import ToolRegistry


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str = "ok"


async def _handler(_args: _Input, _context: ToolExecutionContext) -> dict:
    return {"ok": True}


def _definition(
    name: str,
    *,
    risk: ToolRisk = ToolRisk.READ_ONLY,
    backend: str = "native",
    origin: str | None = None,
    mutates: bool = False,
    workspace_required: bool = False,
    approval: ToolPermission = ToolPermission.AUTO,
    enabled: bool = True,
) -> ToolDefinition:
    return ToolDefinition(
        spec=ToolSpec(
            name=name,
            description=f"{name} test tool",
            input_schema=_Input.model_json_schema(),
            risk=risk,
            workspace_required=workspace_required,
            backend=backend,
            origin=origin,
            mutates=mutates,
            approval=approval,
            enabled=enabled,
        ),
        input_model=_Input,
        handler=_handler,
    )


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_definition("test.read"))
    registry.register(_definition("test.workspace", workspace_required=True))
    registry.register(_definition("test.disabled", enabled=False))
    registry.register(
        _definition(
            "test.mutate",
            risk=ToolRisk.MUTATING,
            mutates=True,
            approval=ToolPermission.APPROVAL_REQUIRED,
        )
    )
    registry.register(_definition("mcp.demo.add", backend="mcp", origin="mcp:demo"))
    return registry


def _context(tmp_path: Path) -> ToolExecutionContext:
    return ToolExecutionContext(
        request_id="phase5e",
        tool_call_id="call",
        sensitivity="private",
        execution_mode="local_only",
        caller_cwd=tmp_path,
    )


def test_phase5e_tool_policy_precedence_is_deterministic(tmp_path):
    policy = ToolPolicy()
    registry = _registry()
    context = _context(tmp_path)

    missing = policy.authorize(None, context, tools_enabled=False)
    globally_disabled = policy.authorize(
        registry.require("test.workspace").spec,
        context,
        tools_enabled=False,
        allow_mutations=True,
    )
    disabled_spec = policy.authorize(
        registry.require("test.disabled").spec,
        context,
        tools_enabled=True,
    )
    workspace_missing = policy.authorize(
        registry.require("test.workspace").spec,
        context,
        tools_enabled=True,
        allow_mutations=True,
    )
    mutating_denied = policy.authorize(
        registry.require("test.mutate").spec,
        context,
        tools_enabled=True,
        allow_mutations=False,
    )
    mutating_preview = policy.authorize(
        registry.require("test.mutate").spec,
        context,
        tools_enabled=True,
        allow_mutations=True,
    )

    assert missing.reason.value == "TOOL_NOT_FOUND"
    assert globally_disabled.reason.value == "TOOL_PERMISSION_DENIED"
    assert disabled_spec.reason.value == "TOOL_PERMISSION_DENIED"
    assert workspace_missing.reason.value == "TOOL_WORKSPACE_REQUIRED"
    assert mutating_denied.reason.value == "TOOL_RISK_NOT_ALLOWED"
    assert mutating_preview.reason.value == "TOOL_APPROVAL_REQUIRED"
    assert mutating_preview.approval_required is True


def test_phase5e_mcp_export_and_authorization_precedence_survives_restart(tmp_path):
    settings = Settings(storage={"database_path": tmp_path / "ai.db"})
    registry = _registry()
    export_service = McpServerExportService(
        McpServerExportRepository(settings.storage.database_path),
        registry,
    )

    exported = export_service.export_tool("test.read")
    assert exported.exported is True
    with pytest.raises(McpServerExportError) as mutating:
        export_service.export_tool("test.mutate")
    with pytest.raises(McpServerExportError) as mcp_backed:
        export_service.export_tool("mcp.demo.add")
    assert mutating.value.code == MCP_EXPORT_RISK_NOT_SUPPORTED
    assert mcp_backed.value.code == MCP_EXPORT_BACKEND_NOT_SUPPORTED

    authz = McpClientAuthorizationService(
        McpServerPrincipalRepository(settings.storage.database_path),
        McpServerGrantRepository(settings.storage.database_path),
        McpServerExportRepository(settings.storage.database_path),
        ToolExecutionRepository(settings.storage.database_path),
        registry,
    )
    principal = authz.create_client(
        alias="client-a",
        issuer="https://issuer.example.invalid",
        client_id="client-a",
    )
    grant = authz.grant_tool("client-a", "test.read")
    assert grant.state == "ACTIVE"

    restarted = McpClientAuthorizationService(
        McpServerPrincipalRepository(settings.storage.database_path),
        McpServerGrantRepository(settings.storage.database_path),
        McpServerExportRepository(settings.storage.database_path),
        ToolExecutionRepository(settings.storage.database_path),
        registry,
    )
    active = restarted.list_grants("client-a")[0]
    assert active.state == "ACTIVE"

    McpServerExportRepository(settings.storage.database_path).set_enabled("test.read", False)
    assert restarted.list_grants("client-a")[0].state == "NOT_EXPORTED"

    McpServerExportRepository(settings.storage.database_path).set_enabled("test.read", True)
    McpServerPrincipalRepository(settings.storage.database_path).set_enabled("client-a", False)
    assert restarted.list_grants("client-a")[0].state == "CLIENT_DISABLED"

    McpServerPrincipalRepository(settings.storage.database_path).set_enabled("client-a", True)
    McpServerGrantRepository(settings.storage.database_path).set_enabled(
        principal.principal_id,
        "test.read",
        False,
    )
    assert restarted.list_grants("client-a")[0].state == "DISABLED"


def test_phase5e_configuration_invalid_states_fail_closed(tmp_path):
    with pytest.raises(ValidationError):
        Settings(
            storage={"database_path": tmp_path / "ai.db"},
            mcp_server_auth={
                "enabled": True,
                "verifier_mode": "jwks",
                "issuer_url": "https://issuer.example.invalid",
                "resource_url": "https://resource.example.invalid/mcp",
            },
        )
    with pytest.raises(ValidationError):
        Settings(
            storage={"database_path": tmp_path / "ai.db"},
            mcp_server_auth={
                "enabled": True,
                "verifier_mode": "jwks",
                "issuer_url": "https://issuer.example.invalid",
                "resource_url": "https://resource.example.invalid/mcp",
                "jwks_url": "file:///tmp/jwks.json",
            },
        )
    with pytest.raises(ValidationError):
        Settings(
            storage={"database_path": tmp_path / "ai.db"},
            mcp_server_auth={
                "enabled": True,
                "issuer_url": "https://issuer.example.invalid",
                "resource_url": "https://resource.example.invalid/mcp",
                "jwt_hs256_secret_env": "MCP_TEST_SECRET",
                "required_scopes": [],
            },
        )
    with pytest.raises(ValidationError):
        Settings(
            storage={"database_path": tmp_path / "ai.db"},
            ollama={"local_fast_keep_alive": ""},
        )
    with pytest.raises(ValidationError):
        Settings(
            storage={"database_path": tmp_path / "ai.db"},
            knowledge={"target_chunk_chars": 800, "chunk_overlap_chars": 800},
        )


def test_phase5e_sqlite_integrity_and_secret_persistence_scan(tmp_path):
    database_path = tmp_path / "ai.db"
    initialize(database_path)
    audit = ToolExecutionRepository(database_path)
    now = datetime.now(UTC).isoformat()
    audit.record(
        {
            "tool_execution_id": "exec-1",
            "request_id": "req-1",
            "tool_call_id": "call-1",
            "tool_name": "test.read",
            "workspace_id": None,
            "risk": "READ_ONLY",
            "status": "succeeded",
            "started_at": now,
            "finished_at": now,
            "duration_ms": 1,
            "approval_required": False,
            "approval_state": "not_required",
            "input_metadata": {
                "caller": "mcp_server",
                "transport": "streamable_http",
                "authenticated": True,
                "client_identity": {
                    "issuer": "https://issuer.example.invalid",
                    "client_id": "client-a",
                    "subject_hash": "sha256:abc",
                    "scopes": ["mcp:read"],
                },
                "argument_keys": ["value"],
                "argument_count": 1,
            },
            "result_metadata": {"status": "succeeded", "content_keys": ["ok"]},
        }
    )

    with connect(database_path) as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        blob = "\n".join(
            str(value)
            for row in connection.execute(
                """
                SELECT input_metadata_json, result_metadata_json
                FROM tool_executions
                """
            )
            for value in row
        )

    assert "Bearer" not in blob
    assert "Authorization" not in blob
    assert "OPENAI_API_KEY" not in blob
    assert "-----BEGIN PRIVATE KEY-----" not in blob
    assert "raw-subject" not in blob
    assert "secret-value" not in blob
    metadata = json.loads(audit.recent()[0]["input_metadata_json"])
    assert metadata["client_identity"]["subject_hash"] == "sha256:abc"


@pytest.mark.asyncio
async def test_phase5e_native_read_only_concurrency_and_sqlite_policy_reads(tmp_path):
    settings = Settings(storage={"database_path": tmp_path / "ai.db"})
    registry = _registry()
    executor = ToolExecutor(
        registry,
        ToolPolicy(),
        ToolExecutionRepository(settings.storage.database_path),
        timeout_seconds=1,
        result_max_chars=6000,
    )
    context = _context(tmp_path)

    results = await asyncio.wait_for(
        asyncio.gather(
            executor.execute(
                ToolInvocation(tool_call_id="a", name="test.read", arguments={"value": "a"}),
                context.model_copy(update={"tool_call_id": "a"}),
                tools_enabled=True,
            ),
            executor.execute(
                ToolInvocation(tool_call_id="b", name="test.read", arguments={"value": "b"}),
                context.model_copy(update={"tool_call_id": "b"}),
                tools_enabled=True,
            ),
        ),
        timeout=2,
    )

    assert results[0].status.value == "succeeded"
    assert results[0].content == {"ok": True}
    assert results[1].status.value == "succeeded"
    assert results[1].content == {"ok": True}
    assert McpServerExportRepository(settings.storage.database_path).enabled_tool_names() == []
    with connect(settings.storage.database_path) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_phase5e_authorization_revoke_disable_and_unexport_are_not_cached(tmp_path):
    settings = Settings(storage={"database_path": tmp_path / "ai.db"})
    registry = _registry()
    export_service = McpServerExportService(
        McpServerExportRepository(settings.storage.database_path),
        registry,
    )
    export_service.export_tool("test.read")
    authz = McpClientAuthorizationService(
        McpServerPrincipalRepository(settings.storage.database_path),
        McpServerGrantRepository(settings.storage.database_path),
        McpServerExportRepository(settings.storage.database_path),
        ToolExecutionRepository(settings.storage.database_path),
        registry,
    )
    principal = authz.create_client(
        alias="client-a",
        issuer="https://issuer.example.invalid",
        client_id="client-a",
    )
    authz.grant_tool("client-a", "test.read")
    identity = type(
        "Identity",
        (),
        {
            "issuer": "https://issuer.example.invalid",
            "client_id": "client-a",
            "subject_hash": None,
        },
    )()

    assert authz.authorize(identity, "test.read").allowed is True
    McpServerGrantRepository(settings.storage.database_path).set_enabled(
        principal.principal_id,
        "test.read",
        False,
    )
    assert authz.authorize(identity, "test.read").reason == "TOOL_NOT_GRANTED"

    authz.grant_tool("client-a", "test.read")
    assert authz.authorize(identity, "test.read").allowed is True
    McpServerPrincipalRepository(settings.storage.database_path).set_enabled("client-a", False)
    assert authz.authorize(identity, "test.read").reason == "CLIENT_DISABLED"

    McpServerPrincipalRepository(settings.storage.database_path).set_enabled("client-a", True)
    assert authz.authorize(identity, "test.read").allowed is True
    export_service.unexport_tool("test.read")
    assert authz.authorize(identity, "test.read").reason == "NOT_EXPORTED"


def test_phase5e_approval_transition_is_atomic_under_double_consume_race(tmp_path):
    approvals = ToolApprovalRepository(tmp_path / "ai.db")
    now = datetime.now(UTC).isoformat()
    approvals.create(
        {
            "approval_id": "approval-race",
            "request_id": "req",
            "tool_call_id": "call",
            "workspace_id": "workspace",
            "tool_name": "workspace.patch",
            "risk": "MUTATING",
            "invocation_hash": "invocation",
            "preview_hash": "preview",
            "precondition_hash": "precondition",
            "state": ApprovalState.PENDING.value,
            "created_at": now,
            "expires_at": "2999-01-01T00:00:00+00:00",
            "metadata": {},
        }
    )

    def approve_once() -> bool:
        return approvals.transition_state(
            "approval-race",
            from_states={ApprovalState.PENDING.value},
            to_state=ApprovalState.APPROVED.value,
            field="decided_at",
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _index: approve_once(), range(2)))

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 1
    assert approvals.get("approval-race")["state"] == ApprovalState.APPROVED.value
    assert approvals.transition_state(
        "approval-race",
        from_states={ApprovalState.APPROVED.value},
        to_state=ApprovalState.CONSUMED.value,
        field="consumed_at",
    )
    assert (
        approvals.transition_state(
            "approval-race",
            from_states={ApprovalState.APPROVED.value},
            to_state=ApprovalState.CONSUMED.value,
            field="consumed_at",
        )
        is False
    )
    assert approvals.get("approval-race")["state"] == ApprovalState.CONSUMED.value


def test_phase5e_sqlite_contention_is_bounded_and_integrity_survives(tmp_path):
    database_path = tmp_path / "ai.db"
    initialize(database_path)
    blocker = connect(database_path)
    blocker.execute("BEGIN EXCLUSIVE")
    blocker.execute(
        """
        INSERT INTO mcp_server_exports (tool_name, enabled, created_at, updated_at)
        VALUES ('blocked.tool', 1, 'now', 'now')
        """
    )
    try:
        with pytest.raises(sqlite3.OperationalError):
            McpServerExportRepository(database_path).set_enabled("other.tool", True)
    finally:
        blocker.rollback()
        blocker.close()

    McpServerExportRepository(database_path).set_enabled("other.tool", True)
    with connect(database_path) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_phase5e_lightweight_imports_have_no_runtime_side_effects(tmp_path, monkeypatch):
    before = {path.name for path in tmp_path.iterdir()}
    monkeypatch.chdir(tmp_path)
    modules = [
        "valhalla_ai.config",
        "valhalla_ai.api.schemas",
        "valhalla_ai.tools.models",
        "valhalla_ai.mcp_server.models",
        "valhalla_ai.providers.base",
    ]
    for name in modules:
        sys.modules.pop(name, None)
        importlib.import_module(name)

    assert {path.name for path in tmp_path.iterdir()} == before


@pytest.mark.asyncio
async def test_phase5e_combined_restart_persistence_across_ai_planes(tmp_path):
    database_path = tmp_path / "combined.db"
    settings = Settings(storage={"database_path": database_path})
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    (workspace_root / "README.md").write_text("Valhalla restart evidence.\n", encoding="utf-8")

    knowledge_repo = KnowledgeRepository(database_path)
    collection = knowledge_repo.create_collection("combined")
    workspace = WorkspaceRepository(database_path).create_workspace(
        name="combined",
        canonical_root=workspace_root,
        collection_id=collection.collection_id,
    )
    run = WorkspaceRepository(database_path).start_run(workspace.workspace_id)
    WorkspaceRepository(database_path).finish_run(
        run.run_id,
        status="completed",
        result={"files_discovered": 1, "files_processed": 1, "files_unchanged": 1},
    )

    mcp_service = McpConfigurationService(settings)
    mcp_service.add_server("demo", sys.executable, ["-m", "demo"], tmp_path.as_posix())
    with connect(database_path) as connection:
        server = connection.execute(
            "SELECT server_id FROM mcp_servers WHERE name = 'demo'"
        ).fetchone()
        assert server is not None
        connection.execute(
            """
            INSERT INTO mcp_discovered_tools (
              server_id, remote_name, description, input_schema_json, schema_hash, last_seen_at
            )
            VALUES (?, 'add', 'Add two integers.', '{"type":"object"}', 'schema-a', 'now')
            """,
            (server["server_id"],),
        )
    allowed = mcp_service.allow_tool("demo", "add", "READ_ONLY")
    assert allowed["state"] == "SERVER_DISABLED"
    mcp_service.set_enabled("demo", True)

    registry = _registry()
    export_service = McpServerExportService(McpServerExportRepository(database_path), registry)
    export_service.export_tool("test.read")
    authz = McpClientAuthorizationService(
        McpServerPrincipalRepository(database_path),
        McpServerGrantRepository(database_path),
        McpServerExportRepository(database_path),
        ToolExecutionRepository(database_path),
        registry,
    )
    authz.create_client(
        alias="client-a",
        issuer="https://issuer.example.invalid",
        client_id="client-a",
    )
    authz.grant_tool("client-a", "test.read")

    restarted_settings = Settings(storage={"database_path": database_path})
    restarted_workspace = WorkspaceRepository(database_path).get_workspace("combined")
    restarted_knowledge = KnowledgeRepository(database_path).status("combined")
    restarted_mcp = McpConfigurationService(restarted_settings)
    restarted_authz = McpClientAuthorizationService(
        McpServerPrincipalRepository(database_path),
        McpServerGrantRepository(database_path),
        McpServerExportRepository(database_path),
        ToolExecutionRepository(database_path),
        registry,
    )

    assert restarted_workspace.workspace_id == workspace.workspace_id
    assert restarted_knowledge["name"] == "combined"
    assert restarted_mcp.inspect_server("demo")["enabled"] is True
    assert restarted_mcp.tool_states("demo")[0]["state"] == "ALLOWED"
    assert McpServerExportRepository(database_path).enabled_tool_names() == ["test.read"]
    assert restarted_authz.list_grants("client-a")[0].state == "ACTIVE"
    with connect(database_path) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
