from __future__ import annotations

import asyncio
import json
import platform
from typing import Annotated

import typer

from valhalla_ai.api.schemas import ChatMessage, ChatRequest, KnowledgeRequest
from valhalla_ai.config import Settings, load_settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.orchestration.router import DeterministicRouter
from valhalla_ai.orchestration.service import OrchestrationError, OrchestrationService
from valhalla_ai.providers.litellm import LiteLLMProvider
from valhalla_ai.providers.ollama import OllamaProvider
from valhalla_ai.storage.database import check_writable
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.repository import BudgetRepository, TelemetryRepository

app = typer.Typer(help="Valhalla AI Mesh local-first CLI.")
knowledge_app = typer.Typer(help="Project-scoped local knowledge commands.")
app.add_typer(knowledge_app, name="knowledge")


async def _service(settings: Settings) -> tuple[OrchestrationService, OllamaProvider]:
    provider = OllamaProvider(str(settings.ollama.base_url), settings.ollama.timeout_seconds)
    cloud_provider = None
    if settings.profile == "hybrid" and settings.cloud.enabled:
        cloud_provider = LiteLLMProvider(
            str(settings.cloud.gateway_url),
            settings.cloud.gateway_key or "",
            settings.cloud.gateway_timeout_seconds,
        )
    telemetry = TelemetryRepository(settings.storage.database_path, settings.storage.log_content)
    knowledge_service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    return (
        OrchestrationService(settings, provider, telemetry, cloud_provider, knowledge_service),
        provider,
    )


async def _knowledge_service(settings: Settings) -> tuple[KnowledgeService, OllamaProvider]:
    provider = OllamaProvider(str(settings.ollama.base_url), settings.ollama.timeout_seconds)
    repository = KnowledgeRepository(settings.storage.database_path)
    return KnowledgeService(settings, repository, provider), provider


def _new_knowledge_service(settings: Settings) -> tuple[KnowledgeService, OllamaProvider]:
    provider = OllamaProvider(str(settings.ollama.base_url), settings.ollama.timeout_seconds)
    repository = KnowledgeRepository(settings.storage.database_path)
    return KnowledgeService(settings, repository, provider), provider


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
    mode: Annotated[str, typer.Option("--mode")] = "local_only",
    allow_cloud: Annotated[bool, typer.Option("--allow-cloud")] = False,
    allow_knowledge_cloud: Annotated[bool, typer.Option("--allow-knowledge-cloud")] = False,
    knowledge: Annotated[list[str] | None, typer.Option("--knowledge")] = None,
    knowledge_mode: Annotated[str, typer.Option("--knowledge-mode")] = "hybrid",
    knowledge_top_k: Annotated[int | None, typer.Option("--knowledge-top-k")] = None,
    sensitivity: Annotated[str, typer.Option("--sensitivity")] = "private",
    fallback_to_local: Annotated[bool, typer.Option("--fallback-to-local")] = False,
    temperature: Annotated[float, typer.Option("--temperature")] = 0.2,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 1000,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run a local AI request."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        try:
            knowledge_request = (
                KnowledgeRequest(
                    collections=knowledge,
                    mode=knowledge_mode,
                    top_k=knowledge_top_k,
                )
                if knowledge
                else None
            )
            response = await service.chat(
                ChatRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    task_type=task_type,
                    force_model=model,
                    execution_mode=mode,
                    allow_cloud=allow_cloud,
                    allow_knowledge_cloud=allow_knowledge_cloud,
                    sensitivity=sensitivity,
                    fallback_to_local=fallback_to_local,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    knowledge=knowledge_request,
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
            typer.echo(f"provider: {response.provider} alias: {response.model_alias}", err=True)
            if response.knowledge.used:
                typer.echo(
                    "knowledge: "
                    f"{response.knowledge.evidence_selected}/"
                    f"{response.knowledge.evidence_available} evidence, "
                    f"{response.knowledge.context_chars} chars",
                    err=True,
                )
            if response.cloud.used:
                cost = response.cloud.actual_cost_usd
                charged = response.cloud.charged_cost_usd
                if cost is not None:
                    typer.echo(f"cloud cost: ${cost:.6f}", err=True)
                elif charged is not None:
                    typer.echo(f"cloud charged reservation: ${charged:.6f}", err=True)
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
                    f"{model.alias}\t{model.provider}\t{model.model}\t"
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


@app.command("cloud-preview")
def cloud_preview(
    prompt: Annotated[str, typer.Argument(help="Prompt to preview for cloud transmission.")],
    model: Annotated[str | None, typer.Option("--model")] = None,
    mode: Annotated[str, typer.Option("--mode")] = "cloud_direct",
    allow_cloud: Annotated[bool, typer.Option("--allow-cloud")] = False,
    allow_knowledge_cloud: Annotated[bool, typer.Option("--allow-knowledge-cloud")] = False,
    knowledge: Annotated[list[str] | None, typer.Option("--knowledge")] = None,
    knowledge_mode: Annotated[str, typer.Option("--knowledge-mode")] = "hybrid",
    knowledge_top_k: Annotated[int | None, typer.Option("--knowledge-top-k")] = None,
    sensitivity: Annotated[str, typer.Option("--sensitivity")] = "private",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show redacted cloud context and policy decisions without inference."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        try:
            knowledge_request = (
                KnowledgeRequest(
                    collections=knowledge,
                    mode=knowledge_mode,
                    top_k=knowledge_top_k,
                )
                if knowledge
                else None
            )
            response = await service.cloud_preview(
                ChatRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    force_model=model,
                    execution_mode=mode,
                    allow_cloud=allow_cloud,
                    allow_knowledge_cloud=allow_knowledge_cloud,
                    sensitivity=sensitivity,
                    knowledge=knowledge_request,
                )
            )
        finally:
            await provider.close()
        if as_json:
            _print_json(response.model_dump())
        else:
            typer.echo(f"eligible: {response.eligible}")
            if response.reason:
                typer.echo(f"reason: {response.reason}")
            typer.echo(f"selected_alias: {response.selected_alias}")
            if response.knowledge.used:
                typer.echo(
                    "knowledge: "
                    f"{response.knowledge.evidence_selected}/"
                    f"{response.knowledge.evidence_available} evidence, "
                    f"{response.knowledge.context_chars} chars"
                )
            typer.echo(f"redacted: {response.redacted}")
            for finding in response.findings:
                typer.echo(f"finding: {finding.type} {finding.severity} x{finding.count}")
            for message in response.messages:
                typer.echo(f"{message.role}: {message.content}")
            if response.budget:
                typer.echo(
                    "budget: reservation "
                    f"${response.budget.get('reservation_usd', 0):.6f}, remaining "
                    f"${response.budget.get('remaining_daily_usd', 0):.6f}"
                )
        return 0 if response.eligible else 1

    raise typer.Exit(asyncio.run(run()))


@app.command()
def budget(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Show today's cloud budget state using UTC day boundaries."""
    settings = load_settings()
    repo = BudgetRepository(settings.storage.database_path)
    data = repo.summary(settings.budgets.daily_usd, settings.budgets.per_request_usd)
    if as_json:
        _print_json(data)
    else:
        typer.echo(f"daily limit: ${data['daily_limit_usd']:.2f}")
        typer.echo(f"spent today: ${data['spent_today_usd']:.6f}")
        typer.echo(f"active reservations: ${data['active_reservations_usd']:.6f}")
        typer.echo(f"remaining: ${data['remaining_usd']:.6f}")
        typer.echo(f"per request: ${data['per_request_limit_usd']:.2f}")


@app.command()
def usage(
    days: Annotated[int, typer.Option("--days", min=1, max=90)] = 7,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Summarize local and cloud attempt telemetry."""
    settings = load_settings()
    repo = TelemetryRepository(settings.storage.database_path, settings.storage.log_content)
    data = repo.usage_summary(days)
    if as_json:
        _print_json(data)
    else:
        for row in data["attempts"]:
            typer.echo(
                f"{row['provider']}\t{row['model_alias']}\t{row['status']}\t"
                f"count={row['count']}\ttokens={row['total_tokens'] or 0}\t"
                f"actual=${row['actual_cost_usd'] or 0:.6f}\t"
                f"reserved=${row['reserved_cost_usd'] or 0:.6f}\t"
                f"avg_ms={row['avg_latency_ms'] or 0:.0f}"
            )


@knowledge_app.command("collections")
def knowledge_collections(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List knowledge collections."""
    settings = load_settings()
    service, provider = _new_knowledge_service(settings)
    try:
        collections = service.list_collections()
    finally:
        asyncio.run(provider.close())
    if as_json:
        _print_json([item.__dict__ for item in collections])
    else:
        for item in collections:
            typer.echo(f"{item.name}\t{item.collection_id}\t{item.description or ''}")


@knowledge_app.command("create")
def knowledge_create(
    name: Annotated[str, typer.Argument(help="Collection name.")],
    description: Annotated[str | None, typer.Option("--description")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Create or update a knowledge collection."""
    settings = load_settings()
    service, provider = _new_knowledge_service(settings)
    try:
        item = service.create_collection(name, description)
    finally:
        asyncio.run(provider.close())
    if as_json:
        _print_json(item.__dict__)
    else:
        typer.echo(f"{item.name}\t{item.collection_id}")


@knowledge_app.command("index")
def knowledge_index(
    collection: Annotated[str, typer.Argument(help="Collection name or ID.")],
    path: Annotated[str, typer.Argument(help="File or directory to index.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Index a local file or directory into a collection."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _knowledge_service(settings)
        try:
            result = await service.index_path(collection, path)
        except OrchestrationError as exc:
            _print_json(
                {"error": {"code": exc.code, "message": exc.message, "details": exc.details}}
            )
            return 1
        finally:
            await provider.close()
        if as_json:
            _print_json(result)
        else:
            typer.echo(
                f"indexed={result['documents_indexed']} chunks={result['chunks_created']} "
                f"skipped={result['files_skipped']} deleted={result['documents_deleted']}"
            )
        return 0

    raise typer.Exit(asyncio.run(run()))


@knowledge_app.command("status")
def knowledge_status(
    collection: Annotated[str, typer.Argument(help="Collection name or ID.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show collection status."""
    settings = load_settings()
    service, provider = _new_knowledge_service(settings)
    try:
        data = service.status(collection)
    except OrchestrationError as exc:
        _print_json({"error": {"code": exc.code, "message": exc.message, "details": exc.details}})
        raise typer.Exit(1) from exc
    finally:
        asyncio.run(provider.close())
    if as_json:
        _print_json(data)
    else:
        typer.echo(f"{data['name']}: documents={data['documents']} chunks={data['chunks']}")
        typer.echo(f"embedding_dimension: {data['embedding_dimension']}")


@knowledge_app.command("search")
def knowledge_search(
    collection: Annotated[str, typer.Argument(help="Collection name or ID.")],
    query: Annotated[str, typer.Argument(help="Search query.")],
    mode: Annotated[str, typer.Option("--mode")] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=50)] = 5,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Search a knowledge collection."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _knowledge_service(settings)
        try:
            results = await service.search(collection, query, top_k=top_k, mode=mode)
        except OrchestrationError as exc:
            _print_json(
                {"error": {"code": exc.code, "message": exc.message, "details": exc.details}}
            )
            return 1
        finally:
            await provider.close()
        if as_json:
            _print_json([item.__dict__ for item in results])
        else:
            for item in results:
                line = ""
                if item.start_line is not None:
                    line = f":{item.start_line}"
                    if item.end_line and item.end_line != item.start_line:
                        line = f"{line}-{item.end_line}"
                typer.echo(f"{item.score:.3f}\t{item.method}\t{item.display_name}{line}")
                typer.echo(item.text[:240].replace("\n", " "))
        return 0

    raise typer.Exit(asyncio.run(run()))


@knowledge_app.command("delete")
def knowledge_delete(
    collection: Annotated[str, typer.Argument(help="Collection name or ID.")],
) -> None:
    """Delete a knowledge collection."""
    settings = load_settings()
    service, provider = _new_knowledge_service(settings)
    try:
        service.delete_collection(collection)
    except OrchestrationError as exc:
        _print_json({"error": {"code": exc.code, "message": exc.message, "details": exc.details}})
        raise typer.Exit(1) from exc
    finally:
        asyncio.run(provider.close())
    typer.echo(f"deleted: {collection}")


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
            embed_ok = settings.models.embedding in available
            typer.echo(
                f"knowledge embedding {settings.models.embedding}: "
                f"{'ok' if embed_ok else 'missing'}"
            )
        finally:
            await provider.close()
        if settings.profile == "offline" or not settings.cloud.enabled:
            typer.echo("cloud: disabled")
        else:
            cloud = LiteLLMProvider(
                str(settings.cloud.gateway_url),
                settings.cloud.gateway_key or "",
                settings.cloud.gateway_timeout_seconds,
            )
            try:
                health = await cloud.health()
                typer.echo(
                    f"litellm: {'ok' if health.reachable else 'failed'} "
                    f"({settings.cloud.gateway_url})"
                )
                failures += 0 if health.reachable else 1
                aliases = {model.name for model in health.models}
                for alias in settings.cloud_model_aliases:
                    ok = alias in aliases
                    typer.echo(f"cloud alias {alias}: {'ok' if ok else 'missing'}")
                    failures += 0 if ok else 1
            finally:
                await cloud.close()
        return 0 if failures == 0 else 1

    raise typer.Exit(asyncio.run(run()))


if __name__ == "__main__":
    app()
