from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from valhalla_ai.api.errors import request_id
from valhalla_ai.api.schemas import (
    ChatRequest,
    ChatResponse,
    ModelsResponse,
    RouteRequest,
    RouteResponse,
)
from valhalla_ai.orchestration.service import OrchestrationService

router = APIRouter(prefix="/v1")


async def get_service_dependency() -> (
    OrchestrationService
):  # replaced by app dependency override in main
    raise RuntimeError("service dependency was not configured")


@router.get("/models", response_model=ModelsResponse)
async def models(
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
) -> ModelsResponse:
    return await service.models()


@router.post("/route", response_model=RouteResponse)
async def route(
    body: RouteRequest,
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
) -> RouteResponse:
    decision = await service.route_prompt(body.prompt, body.task_type, body.force_model)
    return RouteResponse(
        selected_alias=decision.selected_alias,
        selected_model=decision.selected_model,
        reason=decision.reason,
        complexity_score=decision.complexity_score,
        forced=decision.forced,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    body: ChatRequest,
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
) -> ChatResponse:
    return await service.chat(body, request_id=request_id(request))
