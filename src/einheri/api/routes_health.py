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


async def get_metrics_service_dependency():
    raise RuntimeError("service dependency was not configured")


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
async def metrics(
    settings: Annotated[Settings, Depends(get_settings_dependency)],
    service: Annotated[object, Depends(get_metrics_service_dependency)],
) -> Response:
    snapshot = (
        service.metrics_snapshot()
        if hasattr(service, "metrics_snapshot")
        else {
            "requests_total": 0,
            "requests_in_flight": 0,
            "model_concurrency_limit": settings.operations.max_concurrent_model_requests,
            "backpressure_rejections_total": 0,
        }
    )
    mcp_snapshot = {
        "mcp_session_creations_total": snapshot.get("mcp_session_creations_total", 0),
        "mcp_session_reuses_total": snapshot.get("mcp_session_reuses_total", 0),
        "mcp_reconnects_total": snapshot.get("mcp_reconnects_total", 0),
        "mcp_session_failures_total": snapshot.get("mcp_session_failures_total", 0),
        "mcp_active_sessions": snapshot.get("mcp_active_sessions", 0),
    }
    return Response(
        content="# HELP einheri_info Einheri placeholder metric\n"
        "# TYPE einheri_info gauge\n"
        f'einheri_info{{service="einheri",profile="{settings.profile}"}} 1\n'
        "# HELP einheri_requests_total Total chat requests handled by this process\n"
        "# TYPE einheri_requests_total counter\n"
        f"einheri_requests_total {snapshot['requests_total']}\n"
        "# HELP einheri_requests_in_flight Active local model generations\n"
        "# TYPE einheri_requests_in_flight gauge\n"
        f"einheri_requests_in_flight {snapshot['requests_in_flight']}\n"
        "# HELP einheri_model_concurrency_limit Configured local model concurrency limit\n"
        "# TYPE einheri_model_concurrency_limit gauge\n"
        f"einheri_model_concurrency_limit {snapshot['model_concurrency_limit']}\n"
        "# HELP einheri_backpressure_rejections_total Requests rejected by backpressure\n"
        "# TYPE einheri_backpressure_rejections_total counter\n"
        f"einheri_backpressure_rejections_total {snapshot['backpressure_rejections_total']}\n"
        "# HELP einheri_mcp_session_creations_total MCP runtime sessions created\n"
        "# TYPE einheri_mcp_session_creations_total counter\n"
        f"einheri_mcp_session_creations_total {mcp_snapshot['mcp_session_creations_total']}\n"
        "# HELP einheri_mcp_session_reuses_total MCP runtime session reuses\n"
        "# TYPE einheri_mcp_session_reuses_total counter\n"
        f"einheri_mcp_session_reuses_total {mcp_snapshot['mcp_session_reuses_total']}\n"
        "# HELP einheri_mcp_reconnects_total "
        "MCP runtime reconnects after config changes or failures\n"
        "# TYPE einheri_mcp_reconnects_total counter\n"
        f"einheri_mcp_reconnects_total {mcp_snapshot['mcp_reconnects_total']}\n"
        "# HELP einheri_mcp_session_failures_total MCP runtime session failures\n"
        "# TYPE einheri_mcp_session_failures_total counter\n"
        f"einheri_mcp_session_failures_total {mcp_snapshot['mcp_session_failures_total']}\n"
        "# HELP einheri_mcp_active_sessions Active reusable MCP runtime sessions\n"
        "# TYPE einheri_mcp_active_sessions gauge\n"
        f"einheri_mcp_active_sessions {mcp_snapshot['mcp_active_sessions']}\n",
        media_type="text/plain; version=0.0.4",
    )
