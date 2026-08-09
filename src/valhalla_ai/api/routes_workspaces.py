from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from valhalla_ai.config import Settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.orchestration.service import OrchestrationError
from valhalla_ai.storage.workspace import WorkspaceRepository

router = APIRouter(prefix="/v1/workspaces")


class WorkspaceCreateRequest(BaseModel):
    path: str = Field(min_length=1)
    name: str | None = Field(default=None, max_length=80)


async def get_workspace_settings_dependency() -> Settings:
    raise RuntimeError("workspace settings dependency was not configured")


async def get_workspace_knowledge_dependency() -> KnowledgeService:
    raise RuntimeError("workspace knowledge dependency was not configured")


def _repo(settings: Settings) -> WorkspaceRepository:
    return WorkspaceRepository(settings.storage.database_path)


@router.post("")
async def create_workspace(
    body: WorkspaceCreateRequest,
    settings: Annotated[Settings, Depends(get_workspace_settings_dependency)],
    knowledge: Annotated[KnowledgeService, Depends(get_workspace_knowledge_dependency)],
) -> dict[str, Any]:
    root = Path(body.path).expanduser().resolve()
    name = (body.name or root.name).strip()
    collection = knowledge.create_collection(name)
    workspace = _repo(settings).create_workspace(
        name=name,
        canonical_root=root,
        collection_id=collection.collection_id,
    )
    return _repo(settings).status(workspace.workspace_id)


@router.get("")
async def list_workspaces(
    settings: Annotated[Settings, Depends(get_workspace_settings_dependency)],
) -> dict[str, Any]:
    return {"items": [item.__dict__ for item in _repo(settings).list_workspaces()]}


@router.get("/{workspace}")
async def show_workspace(
    workspace: str,
    settings: Annotated[Settings, Depends(get_workspace_settings_dependency)],
) -> dict[str, Any]:
    try:
        return _repo(settings).status(workspace)
    except KeyError as exc:
        raise OrchestrationError("INVALID_REQUEST", "Workspace was not found.") from exc


@router.delete("/{workspace}")
async def delete_workspace(
    workspace: str,
    settings: Annotated[Settings, Depends(get_workspace_settings_dependency)],
    delete_knowledge: bool = False,
) -> dict[str, Any]:
    try:
        removed = _repo(settings).remove_workspace(workspace, delete_knowledge=delete_knowledge)
    except KeyError as exc:
        raise OrchestrationError("INVALID_REQUEST", "Workspace was not found.") from exc
    return {"removed": removed.__dict__, "delete_knowledge": delete_knowledge}


@router.post("/{workspace}/index")
async def index_workspace(
    workspace: str,
    settings: Annotated[Settings, Depends(get_workspace_settings_dependency)],
    knowledge: Annotated[KnowledgeService, Depends(get_workspace_knowledge_dependency)],
) -> dict[str, Any]:
    repo = _repo(settings)
    try:
        item = repo.get_workspace(workspace)
    except KeyError as exc:
        raise OrchestrationError("INVALID_REQUEST", "Workspace was not found.") from exc
    run = repo.start_run(item.workspace_id)
    try:
        result = await knowledge.index_path(item.collection_id, item.canonical_root)
    except OrchestrationError as exc:
        repo.finish_run(
            run.run_id,
            status="failed",
            error_code=exc.code,
            error_summary=exc.message,
        )
        raise
    repo.finish_run(run.run_id, status="completed", result=result)
    return repo.status(item.workspace_id)


@router.get("/{workspace}/status")
async def workspace_status(
    workspace: str,
    settings: Annotated[Settings, Depends(get_workspace_settings_dependency)],
) -> dict[str, Any]:
    try:
        return _repo(settings).status(workspace)
    except KeyError as exc:
        raise OrchestrationError("INVALID_REQUEST", "Workspace was not found.") from exc
