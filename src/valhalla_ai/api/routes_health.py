from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response
from starlette import status

from valhalla_ai.api.schemas import HealthResponse, ReadyResponse
from valhalla_ai.config import SERVICE_NAME, Settings
from valhalla_ai.providers.base import ChatProvider
from valhalla_ai.storage.database import check_writable

router = APIRouter()


async def get_settings_dependency() -> Settings:  # replaced by app dependency override in main
    raise RuntimeError("settings dependency was not configured")


async def get_provider_dependency() -> ChatProvider:  # replaced by app dependency override in main
    raise RuntimeError("provider dependency was not configured")


async def get_cloud_provider_dependency() -> ChatProvider | None:
    raise RuntimeError("cloud provider dependency was not configured")


@router.get("/health", response_model=HealthResponse)
async def health(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
) -> HealthResponse:
    return HealthResponse(status="ok", service=SERVICE_NAME, profile=settings.profile)


@router.get("/ready", response_model=ReadyResponse)
async def ready(
    response: Response,
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    provider: Annotated[ChatProvider, Depends(get_provider_dependency)],
    cloud_provider: Annotated[ChatProvider | None, Depends(get_cloud_provider_dependency)],
) -> ReadyResponse:
    db_writable = check_writable(settings.storage.database_path)
    provider_health = await provider.health()
    available = {model.name for model in provider_health.models}
    model_map = {
        settings.models.lightweight: settings.models.lightweight in available,
        settings.models.general: settings.models.general in available,
    }
    local_ready = db_writable and provider_health.reachable and all(model_map.values())
    cloud_ready = None
    if settings.profile == "hybrid" and settings.cloud.enabled:
        cloud_health = await cloud_provider.health() if cloud_provider is not None else None
        cloud_ready = bool(cloud_health and cloud_health.reachable)
    knowledge = {
        "enabled": settings.knowledge.enabled,
        "embedding_model": settings.models.embedding,
        "embedding_available": settings.models.embedding in available,
    }
    if not local_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    ready_status = "ready" if local_ready else "not_ready"
    if local_ready and settings.profile == "hybrid" and settings.cloud.enabled and not cloud_ready:
        ready_status = "degraded"
    return ReadyResponse(
        status=ready_status,
        profile=settings.profile,
        ollama={"reachable": provider_health.reachable, "models": model_map},
        cloud={"enabled": settings.cloud.enabled, "gateway_reachable": cloud_ready},
        database={"writable": db_writable},
        knowledge=knowledge,
    )


@router.get("/metrics")
async def metrics() -> Response:
    return Response(
        content="# HELP valhalla_ai_info Valhalla AI placeholder metric\n"
        "# TYPE valhalla_ai_info gauge\n"
        'valhalla_ai_info{service="valhalla-ai",profile="offline"} 1\n',
        media_type="text/plain; version=0.0.4",
    )
