from __future__ import annotations

import asyncio
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from valhalla_ai.api.schemas import ChatMessage, ChatRequest, KnowledgeRequest
from valhalla_ai.config import Settings, load_settings
from valhalla_ai.evaluation.retrieval import evaluate_retrieval
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.orchestration.router import DeterministicRouter
from valhalla_ai.orchestration.service import OrchestrationError, OrchestrationService
from valhalla_ai.providers.litellm import LiteLLMProvider
from valhalla_ai.providers.ollama import OllamaProvider
from valhalla_ai.storage.database import check_writable
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.repository import BudgetRepository, TelemetryRepository
from valhalla_ai.storage.tools import ToolExecutionRepository
from valhalla_ai.storage.workspace import Workspace, WorkspaceRepository
from valhalla_ai.tools.builtins import build_tool_registry
from valhalla_ai.tools.executor import ToolExecutor
from valhalla_ai.tools.models import ToolExecutionContext, ToolInvocation
from valhalla_ai.tools.policy import ToolPolicy

app = typer.Typer(help="Valhalla AI Mesh local-first CLI.")
knowledge_app = typer.Typer(help="Project-scoped local knowledge commands.")
workspace_app = typer.Typer(help="Workspace registration commands.")
tools_app = typer.Typer(help="Controlled read-only tool commands.")
app.add_typer(knowledge_app, name="knowledge")
app.add_typer(workspace_app, name="workspace")
app.add_typer(tools_app, name="tools")

INTERACTIVE_GROUNDED_TOP_K = 3
INTERACTIVE_GROUNDED_CONTEXT_CHARS = 4000
INTERACTIVE_GROUNDED_MAX_CHUNKS_PER_SOURCE = 1
INTERACTIVE_GROUNDED_MAX_TOKENS = 384
PLAIN_LOCAL_MAX_TOKENS = 1000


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
    tool_executor = ToolExecutor(
        build_tool_registry(settings, _workspace_repo(settings), knowledge_service),
        ToolPolicy(),
        ToolExecutionRepository(settings.storage.database_path),
        timeout_seconds=settings.tools.timeout_seconds,
        result_max_chars=settings.tools.result_max_chars,
    )
    return (
        OrchestrationService(
            settings,
            provider,
            telemetry,
            cloud_provider,
            knowledge_service,
            tool_executor,
        ),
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


async def _tool_executor(settings: Settings) -> tuple[ToolExecutor, OllamaProvider]:
    service, provider = await _knowledge_service(settings)
    executor = ToolExecutor(
        build_tool_registry(settings, _workspace_repo(settings), service),
        ToolPolicy(),
        ToolExecutionRepository(settings.storage.database_path),
        timeout_seconds=settings.tools.timeout_seconds,
        result_max_chars=settings.tools.result_max_chars,
    )
    return executor, provider


def _print_json(data: object) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _response_metrics(response) -> dict:
    return {
        "success": True,
        "provider": response.provider,
        "model_alias": response.model_alias,
        "model": response.model,
        "finish_reason": response.finish_reason,
        "usage": response.usage.model_dump(),
        "timing": response.timing.model_dump(),
        "knowledge": {
            "used": response.knowledge.used,
            "retrieval_mode": response.knowledge.retrieval_mode,
            "evidence_available": response.knowledge.evidence_available,
            "evidence_selected": response.knowledge.evidence_selected,
            "context_chars": response.knowledge.context_chars,
            "context_truncated": response.knowledge.context_truncated,
            "retrieval_latency_ms": response.knowledge.retrieval_latency_ms,
            "citations": [
                {
                    "id": citation.id,
                    "display_name": citation.display_name,
                    "start_line": citation.start_line,
                    "end_line": citation.end_line,
                    "retrieval_method": citation.retrieval_method,
                    "score": citation.score,
                }
                for citation in response.knowledge.citations
            ],
        },
    }


def _workspace_repo(settings: Settings) -> WorkspaceRepository:
    return WorkspaceRepository(settings.storage.database_path)


def _invocation_cwd(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if value := os.environ.get("VALHALLA_AI_INVOKE_CWD"):
        return Path(value).expanduser().resolve()
    return Path.cwd().resolve()


def _git_root(path: Path) -> Path:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return path
    clean = result.stdout.strip()
    return Path(clean).resolve() if clean else path


def _workspace_root(path: str | None = None) -> Path:
    return _git_root(_invocation_cwd(path))


def _workspace_name(root: Path, explicit: str | None = None) -> str:
    return (explicit or root.name).strip()


def _collection_name(name: str) -> str:
    return name


def _resolve_workspace(settings: Settings, path: str | None = None) -> Workspace | None:
    repo = _workspace_repo(settings)
    repo.mark_stale_running_interrupted()
    return repo.resolve(_invocation_cwd(path))


def _progress_printer() -> Callable[[dict], None]:
    last = {"printed": 0.0}

    def emit(event: dict) -> None:
        now = time.monotonic()
        kind = event.get("event")
        if kind == "scan_started":
            typer.echo("Scanning workspace...", err=True)
            return
        if kind == "scan_completed":
            typer.echo(f"Files discovered: {event.get('files_discovered', 0)}", err=True)
            skipped = event.get("files_skipped", 0)
            if skipped:
                typer.echo(f"Files skipped: {skipped}", err=True)
            return
        if kind == "file_processed" and now - last["printed"] >= 2:
            last["printed"] = now
            typer.echo(
                "Processed: "
                f"{event.get('files_processed', 0)} / {event.get('files_discovered', 0)} "
                f"unchanged={event.get('files_unchanged', 0)} "
                f"changed={event.get('files_changed', 0)} "
                f"chunks={event.get('chunks_created', 0)} "
                f"embedding_batches={event.get('embedding_batches', 0)}",
                err=True,
            )
            return
        if kind == "index_completed":
            typer.echo(
                "Index complete: "
                f"processed={event.get('files_processed', 0)} "
                f"unchanged={event.get('files_unchanged', 0)} "
                f"changed={event.get('files_changed', 0)} "
                f"chunks={event.get('chunks_created', 0)} "
                f"embedding_batches={event.get('embedding_batches', 0)}",
                err=True,
            )

    return emit


async def _run_workspace_index(
    settings: Settings,
    workspace: Workspace,
    *,
    show_progress: bool,
) -> tuple[dict, str]:
    repo = _workspace_repo(settings)
    run = repo.start_run(workspace.workspace_id)
    service, provider = await _knowledge_service(settings)
    terminal_progress = _progress_printer() if show_progress else None

    def progress(event: dict) -> None:
        if terminal_progress is not None:
            terminal_progress(event)
        if event.get("event") in {"scan_completed", "file_processed", "index_completed"}:
            repo.update_run(
                run.run_id,
                files_discovered=int(event.get("files_discovered", 0)),
                files_processed=int(event.get("files_processed", 0)),
                files_unchanged=int(event.get("files_unchanged", 0)),
                files_changed=int(event.get("files_changed", 0)),
                files_skipped=int(event.get("files_skipped", 0)),
                documents_indexed=int(event.get("documents_indexed", 0)),
                documents_deleted=int(event.get("documents_deleted", 0)),
                chunks_created=int(event.get("chunks_created", 0)),
                embedding_batches=int(event.get("embedding_batches", 0)),
            )

    try:
        result = await service.index_path(
            workspace.collection_id,
            workspace.canonical_root,
            progress_callback=progress,
        )
        repo.finish_run(run.run_id, status="completed", result=result)
        return result, "completed"
    except KeyboardInterrupt:
        repo.finish_run(
            run.run_id,
            status="interrupted",
            error_code="INTERRUPTED",
            error_summary="Indexing interrupted by user.",
        )
        raise
    except OrchestrationError as exc:
        repo.finish_run(
            run.run_id,
            status="failed",
            error_code=exc.code,
            error_summary=exc.message,
        )
        raise
    finally:
        await provider.close()


@app.command()
def status(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Show local service dependency status."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        try:
            health = await provider.health()
            models = await service.models()
            workspace = _resolve_workspace(settings)
            workspace_status = (
                _workspace_repo(settings).status(workspace.workspace_id) if workspace else None
            )
            if as_json:
                _print_json(
                    {
                        "service": "valhalla-ai",
                        "profile": settings.profile,
                        "ollama": {"reachable": health.reachable},
                        "models": [model.model_dump() for model in models.models],
                        "workspace": workspace_status,
                    }
                )
                return 0 if health.reachable else 1
            typer.echo("service: valhalla-ai")
            typer.echo(f"profile: {settings.profile}")
            typer.echo(f"ollama: {'reachable' if health.reachable else 'unreachable'}")
            typer.echo(f"database: {settings.storage.database_path}")
            for model in models.models:
                typer.echo(
                    f"{model.alias}: {model.model} "
                    f"({'available' if model.available else 'missing'})"
                )
            if workspace_status:
                ws = workspace_status["workspace"]
                knowledge = workspace_status["knowledge"]
                last_run = workspace_status["last_run"]
                typer.echo("workspace:")
                typer.echo(f"  {ws['name']}")
                typer.echo(f"  {ws['canonical_root']}")
                typer.echo("knowledge:")
                typer.echo(f"  documents: {knowledge['documents']}")
                typer.echo(f"  chunks: {knowledge['chunks']}")
                typer.echo(f"  last run: {last_run['status'] if last_run else 'never'}")
                typer.echo(f"  last completed: {workspace_status['last_indexed_at'] or 'never'}")
                if last_run and last_run["status"] != "completed":
                    typer.echo("Index is incomplete. Run `./val ai index` to reconcile.")
            else:
                typer.echo("workspace: unregistered")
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


@tools_app.command("list")
def tools_list(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """List enabled host-side tools."""

    async def run() -> int:
        settings = load_settings()
        executor, provider = await _tool_executor(settings)
        try:
            specs = [spec.model_dump() for spec in executor.registry.list()]
        finally:
            await provider.close()
        if as_json:
            _print_json(specs)
        else:
            for spec in specs:
                typer.echo(
                    f"{spec['name']}\t{spec['risk']}\t"
                    f"workspace_required={spec['workspace_required']}\t"
                    f"enabled={spec['enabled']}"
                )
        return 0

    raise typer.Exit(asyncio.run(run()))


@tools_app.command("run")
def tools_run(
    name: Annotated[str, typer.Argument(help="Tool name.")],
    args_json: Annotated[str, typer.Argument(help="JSON object arguments.")] = "{}",
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run a read-only tool through the policy/executor."""

    async def run() -> int:
        settings = load_settings()
        executor, provider = await _tool_executor(settings)
        workspace = _resolve_workspace(settings)
        try:
            raw_args = json.loads(args_json)
            if not isinstance(raw_args, dict):
                typer.echo("tool arguments must be a JSON object", err=True)
                return 2
            result = await executor.execute(
                ToolInvocation(tool_call_id="cli-tool-run", name=name, arguments=raw_args),
                ToolExecutionContext(
                    request_id="cli-tool-run",
                    tool_call_id="cli-tool-run",
                    workspace=workspace,
                    workspace_root=Path(workspace.canonical_root) if workspace else None,
                    sensitivity="private",
                    execution_mode="local_only",
                    caller_cwd=_invocation_cwd(),
                ),
                tools_enabled=settings.tools.enabled,
            )
        except json.JSONDecodeError:
            typer.echo("tool arguments must be valid JSON", err=True)
            return 2
        finally:
            await provider.close()
        if as_json:
            _print_json(result.model_dump())
        else:
            typer.echo(f"tool: {result.tool_name}")
            typer.echo(f"status: {result.status.value}")
            if result.error_code:
                typer.echo(f"error: {result.error_code}")
            elif name == "workspace.info":
                workspace_data = result.content.get("workspace", {})
                typer.echo(f"workspace: {workspace_data.get('name')}")
                typer.echo(f"root: {workspace_data.get('canonical_root')}")
            elif name == "workspace.files":
                for entry in result.content.get("entries", []):
                    typer.echo(f"{entry['type']}\t{entry['path']}")
            elif name == "knowledge.search":
                for item in result.content.get("results", []):
                    line = item["display_name"]
                    if item.get("start_line"):
                        line += f":{item['start_line']}"
                    typer.echo(line)
        return 0 if result.error_code is None else 1

    raise typer.Exit(asyncio.run(run()))


@app.command()
def ask(
    prompt: Annotated[str, typer.Argument(help="Prompt to send to local Ollama.")],
    task_type: Annotated[str | None, typer.Option("--task-type")] = None,
    model: Annotated[str | None, typer.Option("--model")] = None,
    mode: Annotated[str, typer.Option("--mode")] = "local_only",
    allow_cloud: Annotated[bool, typer.Option("--allow-cloud")] = False,
    allow_knowledge_cloud: Annotated[bool, typer.Option("--allow-knowledge-cloud")] = False,
    knowledge: Annotated[list[str] | None, typer.Option("--knowledge")] = None,
    no_knowledge: Annotated[bool, typer.Option("--no-knowledge")] = False,
    knowledge_mode: Annotated[str, typer.Option("--knowledge-mode")] = "hybrid",
    knowledge_top_k: Annotated[int | None, typer.Option("--knowledge-top-k")] = None,
    knowledge_context_chars: Annotated[
        int | None,
        typer.Option("--knowledge-context-chars", min=500, max=64000),
    ] = None,
    knowledge_max_chunks_per_source: Annotated[
        int | None,
        typer.Option("--knowledge-max-chunks-per-source", min=1, max=50),
    ] = None,
    sensitivity: Annotated[str, typer.Option("--sensitivity")] = "private",
    fallback_to_local: Annotated[bool, typer.Option("--fallback-to-local")] = False,
    tools: Annotated[bool, typer.Option("--tools")] = False,
    temperature: Annotated[float, typer.Option("--temperature")] = 0.2,
    max_tokens: Annotated[int | None, typer.Option("--max-tokens")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run a local AI request."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        try:
            if no_knowledge and knowledge:
                typer.echo("--no-knowledge cannot be combined with --knowledge", err=True)
                return 2
            workspace = None if knowledge else _resolve_workspace(settings)
            selected_knowledge = knowledge
            if workspace is not None and not no_knowledge:
                selected_knowledge = [workspace.collection_id]
            knowledge_request = (
                KnowledgeRequest(
                    collections=selected_knowledge,
                    mode=knowledge_mode,
                    top_k=knowledge_top_k or INTERACTIVE_GROUNDED_TOP_K,
                    context_max_chars=(
                        knowledge_context_chars or INTERACTIVE_GROUNDED_CONTEXT_CHARS
                    ),
                    max_chunks_per_source=(
                        knowledge_max_chunks_per_source
                        or INTERACTIVE_GROUNDED_MAX_CHUNKS_PER_SOURCE
                    ),
                )
                if selected_knowledge and not no_knowledge
                else None
            )
            effective_max_tokens = (
                max_tokens
                if max_tokens is not None
                else (
                    INTERACTIVE_GROUNDED_MAX_TOKENS
                    if knowledge_request and mode in {"local_only", "local_first"}
                    else PLAIN_LOCAL_MAX_TOKENS
                )
            )
            effective_tools = tools
            metadata = {}
            if workspace is not None:
                metadata = {
                    "workspace_id": workspace.workspace_id,
                    "caller_cwd": _invocation_cwd().as_posix(),
                }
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
                    max_tokens=effective_max_tokens,
                    metadata=metadata,
                    knowledge=knowledge_request,
                    tools_enabled=effective_tools,
                ),
                request_id="cli",
            )
        except OrchestrationError as exc:
            if not as_json and exc.code == "INFERENCE_TIMEOUT":
                typer.echo("Local grounded inference timed out.", err=True)
                if exc.details.get("evidence_selected") is not None:
                    typer.echo(
                        "Evidence: "
                        f"{exc.details.get('evidence_selected')} chunks, "
                        f"{exc.details.get('context_chars')} chars",
                        err=True,
                    )
                typer.echo(
                    "Try: --knowledge-top-k 3 --knowledge-context-chars 4500 --max-tokens 256",
                    err=True,
                )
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
            should_hint_init = (
                response.knowledge.used is False
                and not knowledge
                and not no_knowledge
                and _resolve_workspace(load_settings()) is None
            )
            if should_hint_init:
                typer.echo(
                    "Project knowledge is not initialized for this directory. "
                    "Run `./val ai init` to enable it.",
                    err=True,
                )
            typer.echo(f"provider: {response.provider} alias: {response.model_alias}", err=True)
            if response.knowledge.used:
                typer.echo(
                    "knowledge: "
                    f"{response.knowledge.evidence_selected}/"
                    f"{response.knowledge.evidence_available} evidence, "
                    f"{response.knowledge.context_chars} chars",
                    err=True,
                )
            for call in response.tools.calls:
                typer.echo(f"tool: {call.tool_name} status: {call.status}", err=True)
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
def benchmark(
    prompt: Annotated[str, typer.Argument(help="Prompt to benchmark without printing content.")],
    model: Annotated[str | None, typer.Option("--model")] = None,
    knowledge: Annotated[list[str] | None, typer.Option("--knowledge")] = None,
    no_knowledge: Annotated[bool, typer.Option("--no-knowledge")] = False,
    knowledge_mode: Annotated[str, typer.Option("--knowledge-mode")] = "hybrid",
    knowledge_top_k: Annotated[int | None, typer.Option("--knowledge-top-k")] = None,
    knowledge_context_chars: Annotated[
        int | None,
        typer.Option("--knowledge-context-chars", min=500, max=64000),
    ] = None,
    knowledge_max_chunks_per_source: Annotated[
        int | None,
        typer.Option("--knowledge-max-chunks-per-source", min=1, max=50),
    ] = None,
    max_tokens: Annotated[int, typer.Option("--max-tokens")] = 256,
) -> None:
    """Benchmark a local request and print metadata only."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _service(settings)
        started = time.perf_counter()
        try:
            if no_knowledge and knowledge:
                typer.echo("--no-knowledge cannot be combined with --knowledge", err=True)
                return 2
            workspace = None if knowledge or no_knowledge else _resolve_workspace(settings)
            selected_knowledge = knowledge
            if workspace is not None:
                selected_knowledge = [workspace.collection_id]
            knowledge_request = (
                KnowledgeRequest(
                    collections=selected_knowledge,
                    mode=knowledge_mode,
                    top_k=knowledge_top_k,
                    context_max_chars=knowledge_context_chars,
                    max_chunks_per_source=knowledge_max_chunks_per_source,
                )
                if selected_knowledge and not no_knowledge
                else None
            )
            response = await service.chat(
                ChatRequest(
                    messages=[ChatMessage(role="user", content=prompt)],
                    force_model=model,
                    execution_mode="local_only",
                    allow_cloud=False,
                    allow_knowledge_cloud=False,
                    max_tokens=max_tokens,
                    knowledge=knowledge_request,
                    metadata={"benchmark": True},
                ),
                request_id="cli-benchmark",
            )
            data = _response_metrics(response)
            data["total_wall_ms"] = int((time.perf_counter() - started) * 1000)
            _print_json(data)
            return 0
        except OrchestrationError as exc:
            _print_json(
                {
                    "success": False,
                    "error": {
                        "code": exc.code,
                        "message": exc.message,
                        "details": exc.details,
                    },
                    "total_wall_ms": int((time.perf_counter() - started) * 1000),
                }
            )
            return 1
        finally:
            await provider.close()

    raise typer.Exit(asyncio.run(run()))


@app.command()
def init(
    path: Annotated[str | None, typer.Argument(help="Workspace path.")] = None,
    name: Annotated[str | None, typer.Option("--name")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Register the current workspace and run its first local knowledge index."""

    async def run() -> int:
        settings = load_settings()
        root = _workspace_root(path)
        workspace_name = _workspace_name(root, name)
        repo = _workspace_repo(settings)
        knowledge_service, provider = _new_knowledge_service(settings)
        try:
            collection = knowledge_service.create_collection(_collection_name(workspace_name))
            workspace = repo.create_workspace(
                name=workspace_name,
                canonical_root=root,
                collection_id=collection.collection_id,
            )
        except Exception as exc:
            typer.echo(f"workspace init failed: {exc}", err=True)
            return 1
        finally:
            await provider.close()
        try:
            result, status_value = await _run_workspace_index(
                settings,
                workspace,
                show_progress=not as_json,
            )
        except KeyboardInterrupt:
            typer.echo("Workspace registered. Initial index interrupted.", err=True)
            typer.echo("Run `./val ai index` to continue.", err=True)
            return 130
        except OrchestrationError as exc:
            _print_json(
                {"error": {"code": exc.code, "message": exc.message, "details": exc.details}}
            )
            return 1
        data = {
            "workspace": repo.status(workspace.workspace_id)["workspace"],
            "index": result,
            "status": status_value,
        }
        if as_json:
            _print_json(data)
        else:
            typer.echo(f"workspace: {workspace.name}")
            typer.echo(f"root: {workspace.canonical_root}")
            typer.echo(
                f"indexed={result['documents_indexed']} unchanged={result['files_unchanged']} "
                f"chunks={result['chunks_created']} embedding_batches={result['embedding_batches']}"
            )
        return 0

    raise typer.Exit(asyncio.run(run()))


@app.command()
def index(
    workspace_name: Annotated[str | None, typer.Option("--workspace")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Reindex the current registered workspace."""

    async def run() -> int:
        settings = load_settings()
        repo = _workspace_repo(settings)
        try:
            workspace = (
                repo.get_workspace(workspace_name)
                if workspace_name
                else _resolve_workspace(settings)
            )
        except KeyError:
            typer.echo("workspace not found", err=True)
            return 1
        if workspace is None:
            typer.echo("No workspace is initialized for this directory.", err=True)
            typer.echo("Run `./val ai init` to enable project knowledge.", err=True)
            return 1
        try:
            result, status_value = await _run_workspace_index(
                settings,
                workspace,
                show_progress=not as_json,
            )
        except KeyboardInterrupt:
            typer.echo("Index interrupted. Run `./val ai index` to continue.", err=True)
            return 130
        except OrchestrationError as exc:
            _print_json(
                {"error": {"code": exc.code, "message": exc.message, "details": exc.details}}
            )
            return 1
        if as_json:
            _print_json({"workspace": workspace.__dict__, "index": result, "status": status_value})
        else:
            typer.echo(
                f"indexed={result['documents_indexed']} unchanged={result['files_unchanged']} "
                f"deleted={result['documents_deleted']} chunks={result['chunks_created']} "
                f"embedding_batches={result['embedding_batches']}"
            )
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


@workspace_app.command("list")
def workspace_list(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """List registered workspaces."""
    settings = load_settings()
    repo = _workspace_repo(settings)
    items = repo.list_workspaces()
    if as_json:
        _print_json([item.__dict__ for item in items])
    else:
        for item in items:
            typer.echo(f"{item.name}\t{item.canonical_root}\t{item.collection_id}")


@workspace_app.command("current")
def workspace_current(as_json: Annotated[bool, typer.Option("--json")] = False) -> None:
    """Show the workspace resolved from the current invocation directory."""
    settings = load_settings()
    item = _resolve_workspace(settings)
    if item is None:
        if as_json:
            _print_json({"workspace": None})
        else:
            typer.echo("No workspace is initialized for this directory.")
        raise typer.Exit(1)
    data = _workspace_repo(settings).status(item.workspace_id)
    if as_json:
        _print_json(data)
    else:
        typer.echo(f"{item.name}\t{item.canonical_root}")


@workspace_app.command("show")
def workspace_show(
    workspace: Annotated[str, typer.Argument(help="Workspace name, ID, or root.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show workspace status."""
    settings = load_settings()
    repo = _workspace_repo(settings)
    try:
        data = repo.status(workspace)
    except KeyError as exc:
        typer.echo("workspace not found", err=True)
        raise typer.Exit(1) from exc
    if as_json:
        _print_json(data)
    else:
        ws = data["workspace"]
        knowledge = data["knowledge"]
        last_run = data["last_run"]
        typer.echo(f"workspace: {ws['name']}")
        typer.echo(f"root: {ws['canonical_root']}")
        typer.echo(f"documents: {knowledge['documents']}")
        typer.echo(f"chunks: {knowledge['chunks']}")
        typer.echo(f"last run: {last_run['status'] if last_run else 'never'}")


@workspace_app.command("remove")
def workspace_remove(
    workspace: Annotated[str, typer.Argument(help="Workspace name, ID, or root.")],
    delete_knowledge: Annotated[bool, typer.Option("--delete-knowledge")] = False,
) -> None:
    """Remove a workspace registration. Source files are never removed."""
    settings = load_settings()
    repo = _workspace_repo(settings)
    try:
        removed = repo.remove_workspace(workspace, delete_knowledge=delete_knowledge)
    except KeyError as exc:
        typer.echo("workspace not found", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"removed: {removed.name}")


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


@knowledge_app.command("eval")
def knowledge_eval(
    collection: Annotated[str, typer.Argument(help="Collection name or ID.")],
    mode: Annotated[str, typer.Option("--mode")] = "all",
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=20)] = 10,
    final_top_k: Annotated[int, typer.Option("--final-top-k", min=1, max=10)] = 3,
    final_context_chars: Annotated[
        int,
        typer.Option("--final-context-chars", min=500, max=64000),
    ] = INTERACTIVE_GROUNDED_CONTEXT_CHARS,
    final_max_chunks_per_source: Annotated[
        int | None,
        typer.Option("--final-max-chunks-per-source", min=1, max=50),
    ] = INTERACTIVE_GROUNDED_MAX_CHUNKS_PER_SOURCE,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run the small Valhalla retrieval diagnostic set."""

    async def run() -> int:
        settings = load_settings()
        service, provider = await _knowledge_service(settings)
        try:
            selected_modes = None if mode == "all" else [mode]
            report = await evaluate_retrieval(
                service,
                collection,
                raw_top_k=top_k,
                final_top_k=final_top_k,
                final_context_chars=final_context_chars,
                final_max_chunks_per_source=final_max_chunks_per_source,
                modes=selected_modes,
            )
        except OrchestrationError as exc:
            _print_json(
                {"error": {"code": exc.code, "message": exc.message, "details": exc.details}}
            )
            return 1
        finally:
            await provider.close()
        if as_json:
            _print_json(report)
        else:
            for item in report:
                typer.echo(f"{item['id']}: {item['query']}")
                for stage_name, stage in item["stages"].items():
                    counts = stage["counts"]
                    suffix = ""
                    if stage_name == "final_context":
                        suffix = (
                            f" selected={stage['evidence_selected']} chars={stage['context_chars']}"
                        )
                    typer.echo(
                        f"  {stage_name}: relevant={counts['relevant']} "
                        f"partial={counts['partially_relevant']} noise={counts['noise']}"
                        f"{suffix}"
                    )
                    for result in stage["results"]:
                        typer.echo(
                            f"    {result['rank']}. "
                            f"{result['classification']}\t{result['display_name']}"
                        )
        return 0

    raise typer.Exit(asyncio.run(run()))


@knowledge_app.command("source-status")
def knowledge_source_status(
    collection: Annotated[str, typer.Argument(help="Collection name or ID.")],
    path: Annotated[str, typer.Argument(help="Source file path.")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show whether a source file is indexed in a collection."""
    settings = load_settings()
    service, provider = _new_knowledge_service(settings)
    try:
        data = service.source_status(collection, path)
    except OrchestrationError as exc:
        _print_json({"error": {"code": exc.code, "message": exc.message, "details": exc.details}})
        raise typer.Exit(1) from exc
    finally:
        asyncio.run(provider.close())
    if as_json:
        _print_json(data)
    else:
        typer.echo(f"indexed: {data['indexed']}")
        typer.echo(f"path: {data['path']}")
        if data["indexed"]:
            typer.echo(f"display_name: {data['display_name']}")
            typer.echo(f"chunks: {data['chunks']}")
            typer.echo(f"missing: {data['missing']}")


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
