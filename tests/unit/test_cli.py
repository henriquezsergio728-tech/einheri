from __future__ import annotations

from typer.testing import CliRunner

from valhalla_ai.api.schemas import ModelInfo, ModelsResponse
from valhalla_ai.cli import main as cli_main
from valhalla_ai.config import Settings
from valhalla_ai.knowledge.models import Collection
from valhalla_ai.tools.models import ToolRisk, ToolSpec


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
    assert "workspace.info\tREAD_ONLY\tworkspace_required=True\tenabled=True" in result.output
