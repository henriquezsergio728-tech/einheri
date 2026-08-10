from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from valhalla_ai.config import Settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.knowledge.sources import _ignored as source_path_ignored
from valhalla_ai.storage.workspace import WorkspaceRepository
from valhalla_ai.tools.models import (
    ToolDefinition,
    ToolExecutionContext,
    ToolPermission,
    ToolRisk,
    ToolSpec,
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


class KnowledgeSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["lexical", "vector", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)
    collection: str | None = Field(default=None, max_length=128)


def build_tool_registry(
    settings: Settings,
    workspace_repo: WorkspaceRepository,
    knowledge_service: KnowledgeService,
) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_workspace_info(workspace_repo))
    registry.register(_workspace_files(settings))
    registry.register(_knowledge_search(knowledge_service))
    return registry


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
        start = _safe_workspace_path(root, args.path)
        if not start.exists():
            return {"root": ".", "path": args.path, "entries": [], "missing": True}
        entries: list[dict[str, Any]] = []
        for path in _walk(start, root, args.depth):
            if len(entries) >= args.limit:
                break
            if path == start:
                continue
            relative = path.relative_to(root).as_posix()
            if source_path_ignored(relative, path.name, settings.knowledge.ignore_patterns):
                continue
            if source_path_ignored(relative, path.name, settings.knowledge.secret_patterns):
                continue
            if path.is_symlink():
                try:
                    resolved = path.resolve(strict=True)
                except OSError:
                    continue
                if not _is_relative_to(resolved, root):
                    continue
            entries.append(
                {
                    "path": relative,
                    "type": "directory" if path.is_dir() else "file",
                }
            )
        return {
            "root": context.workspace.name if context.workspace else None,
            "path": start.relative_to(root).as_posix() if start != root else ".",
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
    if not _is_relative_to(resolved, root):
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
            if not _is_relative_to(resolved, root):
                continue
            results.append(child)
            if child.is_dir():
                pending.append((child, current_depth + 1))
    return results


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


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
