from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from valhalla_ai.capabilities import CapabilityService
from valhalla_ai.config import Settings
from valhalla_ai.git_inspection import GitAdapter
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.providers.base import ChatProvider
from valhalla_ai.security.workspace_paths import (
    WorkspacePathError,
    WorkspacePathPolicy,
    is_relative_to,
    looks_binary,
)
from valhalla_ai.storage.workspace import WorkspaceRepository
from valhalla_ai.tools.models import (
    ToolDefinition,
    ToolExecutionContext,
    ToolPermission,
    ToolRisk,
    ToolSpec,
)
from valhalla_ai.tools.mutations import (
    WorkspacePatchInput,
    apply_workspace_patch,
    preview_workspace_patch,
)
from valhalla_ai.tools.registry import ToolRegistry


class EmptyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorkspaceFilesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = "."
    depth: int = Field(default=2, ge=0, le=8)
    limit: int = Field(default=50, ge=1, le=200)

    @field_validator("path")
    @classmethod
    def relative_workspace_path(cls, value: str) -> str:
        clean = value.strip() or "."
        candidate = Path(clean)
        if clean == "/" or candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("workspace path must be relative and contained")
        return clean


class WorkspaceReadInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    max_chars: int = Field(default=6000, ge=1, le=20000)

    @field_validator("path")
    @classmethod
    def relative_workspace_path(cls, value: str) -> str:
        return _validated_relative_path(value)


class KnowledgeSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["lexical", "vector", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)
    collection: str | None = Field(default=None, max_length=128)


class GitStatusInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=80, ge=1, le=200)


class GitDiffInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["working", "staged"] = "working"
    path: str | None = None
    max_chars: int = Field(default=6000, ge=1, le=20000)

    @field_validator("path")
    @classmethod
    def relative_workspace_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validated_relative_path(value)


class GitLogInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=10, ge=1, le=50)


def build_tool_registry(
    settings: Settings,
    workspace_repo: WorkspaceRepository,
    knowledge_service: KnowledgeService,
    provider: ChatProvider,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_system_capabilities(settings, workspace_repo, provider, registry))
    registry.register(_workspace_info(workspace_repo))
    registry.register(_workspace_files(settings))
    registry.register(_workspace_read(settings))
    registry.register(_workspace_patch(settings))
    registry.register(_knowledge_search(knowledge_service))
    registry.register(_git_status(settings))
    registry.register(_git_diff(settings))
    registry.register(_git_log(settings))
    return registry


def _system_capabilities(
    settings: Settings,
    workspace_repo: WorkspaceRepository,
    provider: ChatProvider,
    registry: ToolRegistry,
) -> ToolDefinition:
    async def handler(_args: EmptyInput, context: ToolExecutionContext) -> dict[str, Any]:
        service = CapabilityService(settings, provider, workspace_repo, registry)
        report = await service.report(context.workspace)
        return report.model_dump()

    return ToolDefinition(
        spec=ToolSpec(
            name="system.capabilities",
            description="Return live Valhalla AI Mesh runtime capabilities.",
            input_schema=EmptyInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=False,
            approval=ToolPermission.AUTO,
        ),
        input_model=EmptyInput,
        handler=handler,
    )


def _workspace_info(workspace_repo: WorkspaceRepository) -> ToolDefinition:
    async def handler(_args: EmptyInput, context: ToolExecutionContext) -> dict[str, Any]:
        assert context.workspace is not None
        status = workspace_repo.status(context.workspace.workspace_id)
        workspace = status["workspace"]
        knowledge = status["knowledge"]
        last_run = status["last_run"]
        return {
            "workspace": {
                "name": workspace["name"],
                "canonical_root": workspace["canonical_root"],
                "collection_id": workspace["collection_id"],
                "last_indexed_at": status["last_indexed_at"],
                "last_completed_index_run_id": status["last_completed_index_run_id"],
            },
            "knowledge": {
                "documents": knowledge["documents"],
                "chunks": knowledge["chunks"],
            },
            "last_run": _run_summary(last_run),
        }

    return ToolDefinition(
        spec=ToolSpec(
            name="workspace.info",
            description="Return metadata about the current registered workspace.",
            input_schema=EmptyInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=True,
            approval=ToolPermission.AUTO,
        ),
        input_model=EmptyInput,
        handler=handler,
    )


def _workspace_files(settings: Settings) -> ToolDefinition:
    async def handler(args: WorkspaceFilesInput, context: ToolExecutionContext) -> dict[str, Any]:
        assert context.workspace_root is not None
        root = context.workspace_root
        policy = _workspace_policy(settings, root)
        start = policy.resolve_relative(args.path)
        if not start.exists():
            return {"root": ".", "path": args.path, "entries": [], "missing": True}
        entries: list[dict[str, Any]] = []
        for path in _walk(start, root, args.depth):
            if len(entries) >= args.limit:
                break
            if path == start:
                continue
            if policy.classify(path) != "allowed":
                continue
            if path.is_symlink():
                try:
                    resolved = path.resolve(strict=True)
                except OSError:
                    continue
                if not is_relative_to(resolved, root):
                    continue
            relative = policy.relative_display(path)
            entries.append(
                {
                    "path": relative,
                    "type": "directory" if path.is_dir() else "file",
                }
            )
        return {
            "root": context.workspace.name if context.workspace else None,
            "path": policy.relative_display(start),
            "entries": entries,
            "limit": args.limit,
            "truncated": len(entries) >= args.limit,
        }

    return ToolDefinition(
        spec=ToolSpec(
            name="workspace.files",
            description="List bounded workspace-relative paths without reading file contents.",
            input_schema=WorkspaceFilesInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=True,
            approval=ToolPermission.AUTO,
        ),
        input_model=WorkspaceFilesInput,
        handler=handler,
    )


def _workspace_read(settings: Settings) -> ToolDefinition:
    async def handler(args: WorkspaceReadInput, context: ToolExecutionContext) -> dict[str, Any]:
        assert context.workspace_root is not None
        policy = _workspace_policy(settings, context.workspace_root)
        path = policy.require_readable_file(args.path)
        raw = path.read_bytes()
        if looks_binary(raw):
            raise WorkspacePathError("workspace file appears to be binary")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WorkspacePathError("workspace file is not UTF-8 text") from exc
        lines = text.splitlines()
        start = args.start_line or 1
        end = args.end_line or len(lines)
        if end < start:
            raise WorkspacePathError("end_line must be greater than or equal to start_line")
        selected = "\n".join(lines[start - 1 : end])
        original_chars = len(selected)
        returned = selected[: args.max_chars]
        return {
            "path": policy.relative_display(path),
            "start_line": start,
            "end_line": min(end, len(lines)),
            "content": returned,
            "truncated": len(returned) < original_chars,
            "original_chars": original_chars,
            "returned_chars": len(returned),
        }

    return ToolDefinition(
        spec=ToolSpec(
            name="workspace.read",
            description="Read bounded UTF-8 text from an allowed workspace file.",
            input_schema=WorkspaceReadInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=True,
            approval=ToolPermission.AUTO,
        ),
        input_model=WorkspaceReadInput,
        handler=handler,
    )


def _workspace_patch(settings: Settings) -> ToolDefinition:
    async def handler(_args: WorkspacePatchInput, _context: ToolExecutionContext) -> dict[str, Any]:
        raise RuntimeError("workspace.patch requires approval")

    async def preview(args: WorkspacePatchInput, context: ToolExecutionContext):
        return await preview_workspace_patch(settings, args, context)

    async def apply(args: WorkspacePatchInput, context: ToolExecutionContext, mutation_preview):
        return await apply_workspace_patch(settings, args, context, mutation_preview)

    return ToolDefinition(
        spec=ToolSpec(
            name="workspace.patch",
            description="Apply exact text replacements to an existing workspace file.",
            input_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "operations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "expected_text": {"type": "string"},
                                "replacement_text": {"type": "string"},
                            },
                            "required": ["expected_text", "replacement_text"],
                        },
                    },
                },
                "required": ["path", "operations"],
            },
            risk=ToolRisk.MUTATING,
            workspace_required=True,
            mutates=True,
            approval=ToolPermission.APPROVAL_REQUIRED,
        ),
        input_model=WorkspacePatchInput,
        handler=handler,
        preview_handler=preview,
        apply_handler=apply,
    )


def _knowledge_search(knowledge_service: KnowledgeService) -> ToolDefinition:
    async def handler(args: KnowledgeSearchInput, context: ToolExecutionContext) -> dict[str, Any]:
        collection = context.workspace.collection_id if context.workspace else args.collection
        if collection is None:
            return {"query": args.query, "mode": args.mode, "results": [], "workspace": None}
        item = knowledge_service.get_collection(collection)
        results = await knowledge_service.search(
            collection,
            args.query,
            top_k=args.top_k,
            mode=args.mode,
        )
        return {
            "collection": item.name,
            "query": args.query,
            "mode": args.mode,
            "results": [
                {
                    "id": f"K{index}",
                    "display_name": result.display_name,
                    "start_line": result.start_line,
                    "end_line": result.end_line,
                    "retrieval_method": result.method,
                    "score": result.score,
                    "snippet": result.text[:320],
                }
                for index, result in enumerate(results, start=1)
            ],
        }

    return ToolDefinition(
        spec=ToolSpec(
            name="knowledge.search",
            description="Search local Valhalla knowledge and return bounded source snippets.",
            input_schema=KnowledgeSearchInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=False,
            approval=ToolPermission.AUTO,
        ),
        input_model=KnowledgeSearchInput,
        handler=handler,
    )


def _git_status(settings: Settings) -> ToolDefinition:
    async def handler(args: GitStatusInput, context: ToolExecutionContext) -> dict[str, Any]:
        assert context.workspace_root is not None
        adapter = GitAdapter(
            context.workspace_root,
            _workspace_policy(settings, context.workspace_root),
        )
        return adapter.status(limit=args.limit).model_dump()

    return ToolDefinition(
        spec=ToolSpec(
            name="git.status",
            description="Return bounded read-only Git status for the current workspace.",
            input_schema=GitStatusInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=True,
            approval=ToolPermission.AUTO,
        ),
        input_model=GitStatusInput,
        handler=handler,
    )


def _git_diff(settings: Settings) -> ToolDefinition:
    async def handler(args: GitDiffInput, context: ToolExecutionContext) -> dict[str, Any]:
        assert context.workspace_root is not None
        adapter = GitAdapter(
            context.workspace_root,
            _workspace_policy(settings, context.workspace_root),
        )
        return adapter.diff(
            scope=args.scope,
            path=args.path,
            max_chars=args.max_chars,
        ).model_dump()

    return ToolDefinition(
        spec=ToolSpec(
            name="git.diff",
            description="Return bounded read-only Git diff for the current workspace.",
            input_schema=GitDiffInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=True,
            approval=ToolPermission.AUTO,
        ),
        input_model=GitDiffInput,
        handler=handler,
    )


def _git_log(settings: Settings) -> ToolDefinition:
    async def handler(args: GitLogInput, context: ToolExecutionContext) -> dict[str, Any]:
        assert context.workspace_root is not None
        adapter = GitAdapter(
            context.workspace_root,
            _workspace_policy(settings, context.workspace_root),
        )
        return {"commits": [commit.model_dump() for commit in adapter.log(limit=args.limit)]}

    return ToolDefinition(
        spec=ToolSpec(
            name="git.log",
            description="Return bounded read-only Git commit history for the current workspace.",
            input_schema=GitLogInput.model_json_schema(),
            risk=ToolRisk.READ_ONLY,
            workspace_required=True,
            approval=ToolPermission.AUTO,
        ),
        input_model=GitLogInput,
        handler=handler,
    )


def _validated_relative_path(value: str) -> str:
    raw = value.strip() or "."
    candidate = Path(raw)
    if raw == "/" or candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError("workspace path must be relative and contained")
    return raw


def _workspace_policy(settings: Settings, root: Path) -> WorkspacePathPolicy:
    return WorkspacePathPolicy.from_patterns(
        root,
        ignore_patterns=settings.knowledge.ignore_patterns,
        secret_patterns=settings.knowledge.secret_patterns,
    )


def _safe_workspace_path(root: Path, value: str) -> Path:
    raw = value.strip() or "."
    if raw == "/":
        raise ValueError("workspace path may not be /")
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ValueError("workspace path must be relative")
    if ".." in candidate.parts:
        raise ValueError("workspace path may not contain parent traversal")
    resolved = (root / candidate).resolve()
    if not is_relative_to(resolved, root):
        raise ValueError("workspace path escapes workspace root")
    return resolved


def _walk(start: Path, root: Path, depth: int) -> list[Path]:
    if not start.is_dir():
        return [start]
    results = [start]
    pending = [(start, 0)]
    while pending:
        current, current_depth = pending.pop(0)
        if current_depth >= depth:
            continue
        for child in sorted(current.iterdir(), key=lambda item: item.name):
            try:
                resolved = child.resolve(strict=True)
            except OSError:
                continue
            if not is_relative_to(resolved, root):
                continue
            results.append(child)
            if child.is_dir():
                pending.append((child, current_depth + 1))
    return results


def _run_summary(run: dict[str, Any] | None) -> dict[str, Any] | None:
    if run is None:
        return None
    return {
        "status": run["status"],
        "finished_at": run["finished_at"],
        "files_processed": run["files_processed"],
        "files_unchanged": run["files_unchanged"],
        "files_changed": run["files_changed"],
        "embedding_batches": run["embedding_batches"],
        "error_code": run["error_code"],
    }
