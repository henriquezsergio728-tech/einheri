from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from valhalla_ai.api.errors import request_id
from valhalla_ai.api.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    CloudPreviewRequest,
    CloudPreviewResponse,
    ModelsResponse,
    RouteRequest,
    RouteResponse,
)
from valhalla_ai.orchestration.service import OrchestrationError, OrchestrationService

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
    force_model = body.force_model
    if force_model in service.settings.cloud_model_aliases:
        selected_alias = force_model
        selected_model = force_model
        forced = True
        reason = f"Explicit cloud model override selected {force_model}"
        complexity = service.router._score(body.prompt, body.task_type, 1)[0]
    else:
        decision = await service.route_prompt(body.prompt, body.task_type, force_model)
        selected_alias = decision.selected_alias
        selected_model = decision.selected_model
        forced = decision.forced
        reason = decision.reason
        complexity = decision.complexity_score
    cloud_allowed = (
        service.settings.profile == "hybrid"
        and service.settings.cloud.enabled
        and body.allow_cloud
        and body.sensitivity in service.settings.cloud.allowed_sensitivities
    )
    budget_available = True
    fallback_alias = service.settings.cloud.expert_alias
    if service.settings.profile == "hybrid" and service.settings.cloud.enabled:
        budget_request = ChatRequest(
            messages=[ChatMessage(role="user", content=body.prompt)],
            task_type=body.task_type,
            force_model=fallback_alias,
            execution_mode=body.execution_mode,
            allow_cloud=body.allow_cloud,
            sensitivity=body.sensitivity,
        )
        try:
            budget_plan = service._cloud_budget_plan(
                fallback_alias,
                budget_request.messages,
                budget_request,
            )
            budget = service.budget.preview(
                model_alias=fallback_alias,
                reservation_usd=budget_plan["reservation_usd"],
                daily_limit_usd=service.settings.budgets.daily_usd,
                per_request_usd=service.settings.budgets.per_request_usd,
                mode=service.settings.budgets.mode,
                reservation_basis=service.settings.budgets.reservation_basis,
            )
            budget_available = bool(budget["allowed"])
        except OrchestrationError:
            budget_available = False
    would_escalate = (
        cloud_allowed
        and body.execution_mode == "local_first"
        and service.settings.cloud.escalation_mode == "auto"
        and budget_available
        and complexity >= service.settings.cloud.auto_complexity_threshold
    )
    return RouteResponse(
        selected_alias=selected_alias,
        selected_model=selected_model,
        reason=reason,
        complexity_score=complexity,
        forced=forced,
        execution_mode=body.execution_mode,
        cloud={
            "allowed_by_request": body.allow_cloud,
            "allowed_by_profile": service.settings.profile == "hybrid"
            and service.settings.cloud.enabled,
            "allowed_by_sensitivity": body.sensitivity
            in service.settings.cloud.allowed_sensitivities,
            "budget_available": budget_available,
            "would_escalate": would_escalate,
            "trigger": "complexity_threshold" if would_escalate else None,
            "fallback_alias": fallback_alias if would_escalate else None,
        },
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    body: ChatRequest,
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
) -> ChatResponse:
    return await service.chat(body, request_id=request_id(request))


@router.post("/cloud/preview", response_model=CloudPreviewResponse)
async def cloud_preview(
    body: CloudPreviewRequest,
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
) -> CloudPreviewResponse:
    return await service.cloud_preview(body)
