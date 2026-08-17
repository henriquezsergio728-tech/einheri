from __future__ import annotations

import subprocess
from pathlib import Path

from typer.testing import CliRunner

from einheri.api.schemas import ModelInfo, ModelsResponse
from einheri.capabilities import CapabilityItem, CapabilityReport
from einheri.cli import main as cli_main
from einheri.config import Settings
from einheri.knowledge.models import Collection
from einheri.storage.knowledge import KnowledgeRepository
from einheri.storage.tools import ToolApprovalRepository
from einheri.storage.workspace import WorkspaceRepository
from einheri.tools.models import ToolRisk, ToolSpec


class CliFakeService:
    async def models(self) -> ModelsResponse:
        return ModelsResponse(
            profile="offline",
            models=[
                ModelInfo(
                    alias="local-fast",
                    provider="ollama",
                    model="qwen3:4b-instruct",
                    available=True,
                ),
                ModelInfo(
                    alias="local-general",
                    provider="ollama",
                    model="qwen3:8b",
                    available=True,
                ),
            ],
        )


class CliFakeProvider:
    async def close(self) -> None:
        return None


def test_cli_models_exposes_instruct_lightweight_model(monkeypatch):
    async def fake_service(_settings: Settings):
        return CliFakeService(), CliFakeProvider()

    monkeypatch.setattr(cli_main, "_service", fake_service)
    result = CliRunner().invoke(cli_main.app, ["models"])
    assert result.exit_code == 0
    assert "local-fast\tollama\tqwen3:4b-instruct\tavailable" in result.output
    assert "local-general\tollama\tqwen3:8b\tavailable" in result.output


class CliFakeKnowledgeService:
    def list_collections(self):
        return [
            Collection(
                collection_id="collection-1",
                name="phase3",
                description="local docs",
                created_at="2026-08-08T00:00:00+00:00",
                updated_at="2026-08-08T00:00:00+00:00",
            )
        ]


def test_cli_knowledge_collections(monkeypatch):
    def fake_knowledge_service(_settings: Settings):
        return CliFakeKnowledgeService(), CliFakeProvider()

    monkeypatch.setattr(cli_main, "_new_knowledge_service", fake_knowledge_service)
    result = CliRunner().invoke(cli_main.app, ["knowledge", "collections"])
    assert result.exit_code == 0
    assert "phase3\tcollection-1\tlocal docs" in result.output


class CliFakeToolRegistry:
    def list(self):
        return [
            ToolSpec(
                name="workspace.info",
                description="workspace",
                input_schema={"type": "object"},
                risk=ToolRisk.READ_ONLY,
                workspace_required=True,
            )
        ]


class CliFakeToolExecutor:
    registry = CliFakeToolRegistry()


def test_cli_tools_list_uses_registry(monkeypatch):
    async def fake_tool_executor(_settings: Settings):
        return CliFakeToolExecutor(), CliFakeProvider()

    monkeypatch.setattr(cli_main, "_tool_executor", fake_tool_executor)
    result = CliRunner().invoke(cli_main.app, ["tools", "list"])

    assert result.exit_code == 0
    assert "workspace.info\tREAD_ONLY\tworkspace_required=True\tenabled=True\tnative" in (
        result.output
    )


def test_cli_perf_status_reports_policy(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)

    result = CliRunner().invoke(cli_main.app, ["perf", "status", "--json"])

    assert result.exit_code == 0
    assert '"local-fast": "qwen3:4b-instruct"' in result.output
    assert '"stores_prompt_or_response": false' in result.output
    assert '"sent_explicitly": true' in result.output


def test_cli_approvals_metadata_commands(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    repo = ToolApprovalRepository(settings.storage.database_path)
    repo.create(
        {
            "approval_id": "approval-1",
            "request_id": "req-1",
            "tool_call_id": "call-1",
            "workspace_id": "workspace-1",
            "tool_name": "workspace.patch",
            "risk": "MUTATING",
            "invocation_hash": "inv",
            "preview_hash": "preview",
            "precondition_hash": "pre",
            "state": "PENDING",
            "created_at": "2026-08-10T00:00:00+00:00",
            "expires_at": "2026-08-10T00:05:00+00:00",
            "metadata": {
                "path": "README.md",
                "before_sha256": "before",
                "after_sha256": "after",
                "added_lines": 1,
                "removed_lines": 1,
                "operation_count": 1,
            },
        }
    )
    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)

    listed = CliRunner().invoke(cli_main.app, ["approvals", "list"])
    shown = CliRunner().invoke(cli_main.app, ["approvals", "show", "approval-1", "--json"])
    denied = CliRunner().invoke(cli_main.app, ["approvals", "deny", "approval-1"])

    assert listed.exit_code == 0
    assert "workspace.patch" in listed.output
    assert shown.exit_code == 0
    assert "README.md" in shown.output
    assert "old text" not in shown.output
    assert denied.exit_code == 0
    assert repo.get("approval-1")["state"] == "DENIED"


def test_cli_capabilities_human_and_json(monkeypatch):
    async def fake_report(_settings, _provider, _workspace):
        return CapabilityReport(
            profile="offline",
            workspace=None,
            capabilities=[
                CapabilityItem(
                    key="local_inference",
                    name="Local inference",
                    state="READY",
                    enabled=True,
                    available=True,
                    details={"model": "qwen3:4b-instruct"},
                )
            ],
            commands=["ein doctor"],
        )

    monkeypatch.setattr(cli_main, "_capability_report", fake_report)
    monkeypatch.setattr(cli_main, "_resolve_workspace", lambda _settings: None)

    human = CliRunner().invoke(cli_main.app, ["capabilities"])
    as_json = CliRunner().invoke(cli_main.app, ["capabilities", "--json"])

    assert human.exit_code == 0
    assert "Local inference" in human.output
    assert "READY" in human.output
    assert as_json.exit_code == 0
    assert '"local_inference"' in as_json.output


def _settings(tmp_path: Path) -> Settings:
    return Settings(storage={"database_path": tmp_path / "ai.db"})


def _mcp_settings(tmp_path: Path) -> Settings:
    server = Path(__file__).resolve().parents[1] / "fixtures" / "mcp" / "demo_server.py"
    return Settings(
        storage={"database_path": tmp_path / "ai.db"},
        mcp={
            "enabled": True,
            "servers": [
                {
                    "name": "demo",
                    "command": (
                        Path(__file__).resolve().parents[2] / ".venv" / "bin" / "python"
                    ).as_posix(),
                    "args": [server.as_posix()],
                    "cwd": Path(__file__).resolve().parents[2],
                    "tools": [{"remote_name": "add", "risk": "READ_ONLY"}],
                }
            ],
        },
    )


def test_cli_inspect_workspace(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    workspace_repo = WorkspaceRepository(settings.storage.database_path)
    collection = KnowledgeRepository(settings.storage.database_path).create_collection("repo")
    workspace_repo.create_workspace(
        name="repo",
        canonical_root=root,
        collection_id=collection.collection_id,
    )

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setenv("EINHERI_INVOKE_CWD", str(root))
    result = CliRunner().invoke(cli_main.app, ["inspect", "workspace"])

    assert result.exit_code == 0
    assert "workspace: repo" in result.output
    assert "documents: 0" in result.output


def test_cli_git_commands(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init"], cwd=root, check=True, capture_output=True)
    (root / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "initial",
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    (root / "README.md").write_text("hello\nchanged\n", encoding="utf-8")
    workspace_repo = WorkspaceRepository(settings.storage.database_path)
    collection = KnowledgeRepository(settings.storage.database_path).create_collection("repo")
    workspace_repo.create_workspace(
        name="repo",
        canonical_root=root,
        collection_id=collection.collection_id,
    )

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setenv("EINHERI_INVOKE_CWD", str(root))

    status = CliRunner().invoke(cli_main.app, ["git", "status"])
    diff = CliRunner().invoke(cli_main.app, ["git", "diff", "--stat"])
    log = CliRunner().invoke(cli_main.app, ["git", "log", "--limit", "1"])

    assert status.exit_code == 0
    assert "README.md" in status.output
    assert diff.exit_code == 0
    assert "README.md" in diff.output
    assert log.exit_code == 0
    assert "initial" in log.output


def test_cli_mcp_operator_commands(monkeypatch, tmp_path):
    settings = _mcp_settings(tmp_path)
    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setenv("EINHERI_MCP_SERVERS_JSON", "test-override")

    listed = CliRunner().invoke(cli_main.app, ["mcp", "list"])
    inspected = CliRunner().invoke(cli_main.app, ["mcp", "inspect", "demo"])
    tools = CliRunner().invoke(cli_main.app, ["mcp", "tools", "demo"])
    doctor = CliRunner().invoke(cli_main.app, ["mcp", "doctor", "demo"])

    assert listed.exit_code == 0
    assert "config_source: environment_override" in listed.output
    assert "demo\tenabled\ttools=1" in listed.output
    assert inspected.exit_code == 0
    assert "command:" in inspected.output
    assert "config_source" not in inspected.output
    assert "allowed tools: 1" in inspected.output
    assert tools.exit_code == 0
    assert "add\tmcp.demo.add\tREAD_ONLY\tIMPORTED" in tools.output
    assert "new_unconfigured" in tools.output
    assert "UNCONFIGURED" in tools.output
    assert doctor.exit_code == 0
    assert "health: PASS" in doctor.output


def test_cli_mcp_persistent_lifecycle(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    server = Path(__file__).resolve().parents[1] / "fixtures" / "mcp" / "demo_server.py"
    project_root = Path(__file__).resolve().parents[2]
    runner = CliRunner()
    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.delenv("EINHERI_MCP_SERVERS_JSON", raising=False)

    added = runner.invoke(
        cli_main.app,
        [
            "mcp",
            "add",
            "demo",
            "--command",
            (project_root / ".venv" / "bin" / "python").as_posix(),
            "--arg",
            server.as_posix(),
            "--cwd",
            project_root.as_posix(),
        ],
    )
    listed = runner.invoke(cli_main.app, ["mcp", "list"])
    refreshed = runner.invoke(cli_main.app, ["mcp", "refresh", "demo"])
    allowed = runner.invoke(cli_main.app, ["mcp", "allow-tool", "demo", "add"])
    enabled = runner.invoke(cli_main.app, ["mcp", "enable", "demo"])
    tools = runner.invoke(cli_main.app, ["mcp", "tools", "demo"])
    disabled = runner.invoke(cli_main.app, ["mcp", "disable", "demo"])
    removed = runner.invoke(cli_main.app, ["mcp", "remove", "demo", "--yes"])

    assert added.exit_code == 0
    assert "state: disabled" in added.output
    assert listed.exit_code == 0
    assert "config_source: persistent" in listed.output
    assert "demo\tdisabled" in listed.output
    assert refreshed.exit_code == 0
    assert "add\tBLOCKED" in refreshed.output
    assert allowed.exit_code == 0
    assert "mcp.demo.add" in allowed.output
    assert enabled.exit_code == 0
    assert tools.exit_code == 0
    assert "add\tmcp.demo.add\tREAD_ONLY\tALLOWED" in tools.output
    assert disabled.exit_code == 0
    assert removed.exit_code == 0
    assert "configuration only" in removed.output


def test_cli_help_uses_current_product_terms():
    help_result = CliRunner().invoke(cli_main.app, ["--help"])
    ask_result = CliRunner().invoke(cli_main.app, ["ask", "--help"])

    assert help_result.exit_code == 0
    assert ask_result.exit_code == 0
    assert "AI Mesh" not in help_result.output
    assert "local Ollama" not in ask_result.output
    assert "Einheri" in help_result.output
    assert "Prompt to send through Einheri." in ask_result.output
