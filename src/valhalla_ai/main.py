from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.responses import Response

from valhalla_ai.api.errors import (
    error_response,
    orchestration_exception_handler,
    validation_exception_handler,
)
from valhalla_ai.api.routes_chat import get_service_dependency
from valhalla_ai.api.routes_chat import router as chat_router
from valhalla_ai.api.routes_health import (
    get_cloud_provider_dependency,
    get_provider_dependency,
    get_settings_dependency,
)
from valhalla_ai.api.routes_health import (
    router as health_router,
)
from valhalla_ai.api.routes_knowledge import get_knowledge_service_dependency
from valhalla_ai.api.routes_knowledge import router as knowledge_router
from valhalla_ai.api.routes_tools import get_tool_service_dependency
from valhalla_ai.api.routes_tools import router as tools_router
from valhalla_ai.api.routes_workspaces import (
    get_workspace_knowledge_dependency,
    get_workspace_settings_dependency,
)
from valhalla_ai.api.routes_workspaces import router as workspace_router
from valhalla_ai.config import SERVICE_NAME, get_settings
from valhalla_ai.knowledge.service import KnowledgeService
from valhalla_ai.logging import configure_logging
from valhalla_ai.mcp_gateway.tools import import_mcp_tools
from valhalla_ai.orchestration.service import OrchestrationError, OrchestrationService
from valhalla_ai.providers.litellm import LiteLLMProvider
from valhalla_ai.providers.ollama import OllamaProvider
from valhalla_ai.storage.knowledge import KnowledgeRepository
from valhalla_ai.storage.repository import TelemetryRepository
from valhalla_ai.storage.tools import ToolApprovalRepository, ToolExecutionRepository
from valhalla_ai.storage.workspace import WorkspaceRepository
from valhalla_ai.tools.builtins import build_tool_registry
from valhalla_ai.tools.executor import ToolExecutor
from valhalla_ai.tools.policy import ToolPolicy


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        configure_logging(settings.log_level)
        provider = OllamaProvider(str(settings.ollama.base_url), settings.ollama.timeout_seconds)
        cloud_provider = None
        if settings.profile == "hybrid" and settings.cloud.enabled:
            cloud_provider = LiteLLMProvider(
                str(settings.cloud.gateway_url),
                settings.cloud.gateway_key or "",
                settings.cloud.gateway_timeout_seconds,
            )
        telemetry = TelemetryRepository(
            settings.storage.database_path, settings.storage.log_content
        )
        knowledge_service = KnowledgeService(
            settings,
            KnowledgeRepository(settings.storage.database_path),
            provider,
        )
        registry = build_tool_registry(
            settings,
            WorkspaceRepository(settings.storage.database_path),
            knowledge_service,
            provider,
        )
        await import_mcp_tools(settings, registry)
        tool_executor = ToolExecutor(
            registry,
            ToolPolicy(),
            ToolExecutionRepository(settings.storage.database_path),
            ToolApprovalRepository(settings.storage.database_path),
            timeout_seconds=settings.tools.timeout_seconds,
            result_max_chars=settings.tools.result_max_chars,
            approval_ttl_seconds=settings.tools.approval_ttl_seconds,
        )
        service = OrchestrationService(
            settings,
            provider,
            telemetry,
            cloud_provider,
            knowledge_service,
            tool_executor,
        )
        app.state.settings = settings
        app.state.provider = provider
        app.state.cloud_provider = cloud_provider
        app.state.service = service
        app.state.knowledge_service = knowledge_service
        yield
        await provider.close()
        if cloud_provider is not None:
            await cloud_provider.close()

    api = FastAPI(title="Valhalla AI Mesh", version="0.1.0", lifespan=lifespan)
    _install_routes(api)
    return api


def create_test_app(settings, provider, cloud_provider=None) -> FastAPI:
    api = FastAPI(title="Valhalla AI Mesh", version="0.1.0")
    telemetry = TelemetryRepository(settings.storage.database_path, settings.storage.log_content)
    api.state.settings = settings
    api.state.provider = provider
    api.state.cloud_provider = cloud_provider
    knowledge_service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    tool_executor = ToolExecutor(
        build_tool_registry(
            settings,
            WorkspaceRepository(settings.storage.database_path),
            knowledge_service,
            provider,
        ),
        ToolPolicy(),
        ToolExecutionRepository(settings.storage.database_path),
        ToolApprovalRepository(settings.storage.database_path),
        timeout_seconds=settings.tools.timeout_seconds,
        result_max_chars=settings.tools.result_max_chars,
        approval_ttl_seconds=settings.tools.approval_ttl_seconds,
    )
    api.state.service = OrchestrationService(
        settings,
        provider,
        telemetry,
        cloud_provider,
        knowledge_service,
        tool_executor,
    )
    api.state.knowledge_service = knowledge_service
    _install_routes(api)
    return api


def _install_routes(api: FastAPI) -> None:
    @api.middleware("http")
    async def request_boundaries(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ):
        request.state.request_id = request.headers.get("x-request-id") or str(uuid4())
        settings = (
            request.app.state.settings if hasattr(request.app.state, "settings") else get_settings()
        )
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > settings.limits.max_body_bytes:
            return error_response(
                code="INVALID_REQUEST",
                message="Request body is too large.",
                request_id_value=request.state.request_id,
            )
        return await call_next(request)

    async def _settings(request: Request):
        return request.app.state.settings

    async def _provider(request: Request):
        return request.app.state.provider

    async def _cloud_provider(request: Request):
        return request.app.state.cloud_provider

    async def _service(request: Request):
        return request.app.state.service

    async def _knowledge_service(request: Request):
        return request.app.state.knowledge_service

    api.dependency_overrides[get_settings_dependency] = _settings
    api.dependency_overrides[get_provider_dependency] = _provider
    api.dependency_overrides[get_cloud_provider_dependency] = _cloud_provider
    api.dependency_overrides[get_service_dependency] = _service
    api.dependency_overrides[get_tool_service_dependency] = _service
    api.dependency_overrides[get_knowledge_service_dependency] = _knowledge_service
    api.dependency_overrides[get_workspace_settings_dependency] = _settings
    api.dependency_overrides[get_workspace_knowledge_dependency] = _knowledge_service
    api.add_exception_handler(OrchestrationError, orchestration_exception_handler)
    api.add_exception_handler(RequestValidationError, validation_exception_handler)
    api.include_router(health_router)
    api.include_router(chat_router)
    api.include_router(knowledge_router)
    api.include_router(workspace_router)
    api.include_router(tools_router)

    @api.get("/internal/ai/healthz")
    async def internal_healthz() -> dict[str, str]:
        return {"status": "ok", "service": SERVICE_NAME}


app = create_app()
