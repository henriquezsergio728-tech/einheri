from __future__ import annotations

import asyncio
import json
import platform
from typing import Annotated

import typer

from valhalla_ai.api.schemas import ChatMessage, ChatRequest
from valhalla_ai.config import Settings, load_settings
from valhalla_ai.orchestration.router import DeterministicRouter
from valhalla_ai.orchestration.service import OrchestrationError, OrchestrationService
from valhalla_ai.providers.ollama import OllamaProvider
from valhalla_ai.storage.database import check_writable
from valhalla_ai.storage.repository import TelemetryRepository

app = typer.Typer(help="Valhalla AI Mesh Phase 1 local CLI.")


async def _service(settings: Settings) -> tuple[OrchestrationService, OllamaProvider]:
    provider = OllamaProvider(str(settings.ollama.base_url), settings.ollama.timeout_seconds)
    telemetry = TelemetryRepository(settings.storage.database_path, settings.storage.log_content)
    return OrchestrationService(settings, provider, telemetry), provider


def _print_json(data: object) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


@app.command()
def status() -> None:
    """Show local service dependency status."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        try:
            health = await provider.health()
            models = await service.models()
            typer.echo("service: valhalla-ai")
            typer.echo(f"profile: {settings.profile}")
            typer.echo(f"ollama: {'reachable' if health.reachable else 'unreachable'}")
            typer.echo(f"database: {settings.storage.database_path}")
            for model in models.models:
                typer.echo(
                    f"{model.alias}: {model.model} "
                    f"({'available' if model.available else 'missing'})"
                )
            return 0 if health.reachable else 1
        finally:
            await provider.close()

    raise typer.Exit(asyncio.run(run()))


@app.command()
def route(
    prompt: Annotated[str, typer.Argument(help="Prompt to route without inference.")],
    task_type: Annotated[str | None, typer.Option("--task-type")] = None,
    model: Annotated[str | None, typer.Option("--model")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show deterministic model routing decision."""
    settings = load_settings()
    router = DeterministicRouter(settings)
    try:
        decision = router.route(prompt=prompt, task_type=task_type, force_model=model)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    data = {
        "selected_alias": decision.selected_alias,
        "selected_model": decision.selected_model,
        "reason": decision.reason,
        "complexity_score": decision.complexity_score,
        "forced": decision.forced,
    }
    if as_json:
        _print_json(data)
    else:
        typer.echo(f"{decision.selected_alias} -> {decision.selected_model}")
        typer.echo(f"score: {decision.complexity_score}")
        typer.echo(f"reason: {decision.reason}")


@app.command()
def ask(
    prompt: Annotated[str, typer.Argument(help="Prompt to send to local Ollama.")],
    task_type: Annotated[str | None, typer.Option("--task-type")] = None,
    model: Annotated[str | None, typer.Option("--model")] = None,
    temperature: Annotated[float, typer.Option("--temperature")] = 0.2,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 1000,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run a local AI request."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        try:
            response = await service.chat(
                ChatRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    task_type=task_type,
                    force_model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ),
                request_id="cli",
            )
        except OrchestrationError as exc:
            _print_json(
                {
                    "error": {
                        "code": exc.code,
                        "message": exc.message,
                        "request_id": "cli",
                        "details": exc.details,
                    }
                }
            )
            return 1
        finally:
            await provider.close()
        if as_json:
            _print_json(response.model_dump())
        else:
            typer.echo(response.content)
        return 0

    raise typer.Exit(asyncio.run(run()))


@app.command()
def models(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """List configured local model aliases and availability."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        try:
            response = await service.models()
        finally:
            await provider.close()
        if as_json:
            _print_json(response.model_dump())
        else:
            for model in response.models:
                typer.echo(
                    f"{model.alias}\tollama\t{model.model}\t"
                    f"{'available' if model.available else 'missing'}"
                )
        return 0

    raise typer.Exit(asyncio.run(run()))


@app.command()
def history(limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 20) -> None:
    """Show recent local request telemetry."""
    settings = load_settings()
    repo = TelemetryRepository(settings.storage.database_path, settings.storage.log_content)
    for item in repo.recent(limit):
        typer.echo(
            f"{item['created_at']}\t{item['status']}\t{item['selected_alias']}\t"
            f"{item['model']}\t{item['complexity_score']}\t{item['request_id']}"
        )


@app.command()
def doctor() -> None:
    """Run local environment diagnostics."""

    async def run() -> int:
        failures = 0
        try:
            settings = load_settings()
            typer.echo(f"python: {platform.python_version()} ok")
            typer.echo(f"config: {settings.profile} ok")
        except Exception as exc:
            typer.echo(f"config: failed: {exc}", err=True)
            return 1

        db_ok = check_writable(settings.storage.database_path)
        typer.echo(f"database: {'ok' if db_ok else 'failed'} ({settings.storage.database_path})")
        failures += 0 if db_ok else 1

        provider = OllamaProvider(str(settings.ollama.base_url), settings.ollama.timeout_seconds)
        try:
            health = await provider.health()
            typer.echo(
                f"ollama: {'ok' if health.reachable else 'failed'} ({settings.ollama.base_url})"
            )
            failures += 0 if health.reachable else 1
            available = {model.name for model in health.models}
            for required in (settings.models.lightweight, settings.models.general):
                ok = required in available
                typer.echo(f"model {required}: {'ok' if ok else 'missing'}")
                failures += 0 if ok else 1
        finally:
            await provider.close()
        return 0 if failures == 0 else 1

    raise typer.Exit(asyncio.run(run()))


if __name__ == "__main__":
    app()
