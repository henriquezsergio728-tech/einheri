from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response
from starlette import status

from einheri.api.schemas import HealthResponse, ReadyResponse
from einheri.config import SERVICE_NAME, Settings
from einheri.providers.base import ChatProvider
from einheri.storage.database import check_writable
from einheri.version import get_version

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
    return HealthResponse(
        status="ok",
        service=SERVICE_NAME,
        profile=settings.profile,
        version=get_version(),
    )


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
    local_models_ready = provider_health.reachable and all(model_map.values())
    local_ready = db_writable and local_models_ready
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
    if local_ready:
        ready_status = "ready"
    elif db_writable and not provider_health.reachable:
        ready_status = "degraded"
    else:
        ready_status = "not_ready"
    if local_ready and settings.profile == "hybrid" and settings.cloud.enabled and not cloud_ready:
        ready_status = "degraded"
    return ReadyResponse(
        status=ready_status,
        service=SERVICE_NAME,
        profile=settings.profile,
        version=get_version(),
        ollama={"reachable": provider_health.reachable, "models": model_map},
        cloud={"enabled": settings.cloud.enabled, "gateway_reachable": cloud_ready},
        database={"writable": db_writable},
        knowledge=knowledge,
    )


@router.get("/metrics")
async def metrics() -> Response:
    return Response(
        content="# HELP einheri_info Einheri placeholder metric\n"
        "# TYPE einheri_info gauge\n"
        'einheri_info{service="einheri",profile="offline"} 1\n',
        media_type="text/plain; version=0.0.4",
    )
