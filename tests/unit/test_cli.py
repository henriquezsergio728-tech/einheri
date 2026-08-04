from __future__ import annotations

from typer.testing import CliRunner

from valhalla_ai.api.schemas import ModelInfo, ModelsResponse
from valhalla_ai.cli import main as cli_main
from valhalla_ai.config import Settings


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
