from __future__ import annotations

import json
import time
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, Request
from starlette.responses import JSONResponse, StreamingResponse

from einheri.api.errors import request_id
from einheri.api.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    CloudPreviewRequest,
    CloudPreviewResponse,
    ModelsResponse,
    RouteRequest,
    RouteResponse,
)
from einheri.orchestration.service import OrchestrationError, OrchestrationService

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


@router.post("/chat/stream")
async def chat_stream(
    request: Request,
    body: ChatRequest,
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
) -> StreamingResponse:
    async def events():
        try:
            async for event in service.chat_stream(body, request_id=request_id(request)):
                if await request.is_disconnected():
                    break
                yield _sse(event)
        except OrchestrationError as exc:
            yield _sse(
                {
                    "event": "response.error",
                    "error": {
                        "code": exc.code,
                        "message": exc.message,
                        "request_id": request_id(request),
                        "details": exc.details,
                    },
                }
            )

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/chat/completions")
async def openai_chat_completions(
    request: Request,
    body: dict,
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
):
    unsupported = sorted(
        set(body)
        - {
            "model",
            "messages",
            "temperature",
            "max_tokens",
            "stream",
        }
    )
    if unsupported:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "Unsupported OpenAI-compatible subset field.",
                    "type": "invalid_request_error",
                    "code": "unsupported_field",
                    "param": unsupported[0],
                }
            },
        )
    try:
        chat_request = _openai_chat_request(body)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                    "code": "invalid_request",
                }
            },
        )
    if body.get("stream") is True:
        return _openai_stream_response(request, chat_request, service)
    try:
        response = await service.chat(chat_request, request_id=request_id(request))
    except OrchestrationError as exc:
        return _openai_error(exc, request_id(request))
    return _openai_completion(response.model_dump())


@router.post("/cloud/preview", response_model=CloudPreviewResponse)
async def cloud_preview(
    body: CloudPreviewRequest,
    service: Annotated[OrchestrationService, Depends(get_service_dependency)],
) -> CloudPreviewResponse:
    return await service.cloud_preview(body)


def _sse(payload: dict) -> str:
    event_name = payload.get("event")
    prefix = f"event: {event_name}\n" if isinstance(event_name, str) else ""
    return f"{prefix}data: {json.dumps(payload, default=str, separators=(',', ':'))}\n\n"


def _openai_chat_request(body: dict) -> ChatRequest:
    model = body.get("model") or "local-fast"
    if model not in {"local-fast", "local-general"}:
        raise ValueError("model must be local-fast or local-general")
    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")
    messages = []
    for item in raw_messages:
        if not isinstance(item, dict):
            raise ValueError("messages entries must be objects")
        role = item.get("role")
        content = item.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("messages entries require role and string content")
        messages.append(ChatMessage(role=role, content=content))
    return ChatRequest(
        messages=messages,
        force_model=model,
        temperature=body.get("temperature", 0.2),
        max_tokens=body.get("max_tokens", 1000),
        metadata={"client_surface": "openai_compat"},
    )


def _openai_completion(response: dict) -> dict:
    completion_id = f"chatcmpl-{response['request_id']}"
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": response["model_alias"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": response["content"]},
                "finish_reason": response.get("finish_reason") or "stop",
            }
        ],
        "usage": response["usage"],
        "einheri": {
            "provider_model": response["model"],
            "timing": response["timing"],
        },
    }


def _openai_stream_response(
    request: Request,
    chat_request: ChatRequest,
    service: OrchestrationService,
) -> StreamingResponse:
    stream_id = f"chatcmpl-{uuid4()}"

    async def events():
        try:
            async for event in service.chat_stream(chat_request, request_id=request_id(request)):
                if await request.is_disconnected():
                    break
                name = event.get("event")
                if name == "response.started":
                    yield _openai_sse(
                        {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": chat_request.force_model or "local-fast",
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                            ],
                        }
                    )
                elif name == "response.delta":
                    yield _openai_sse(
                        {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": chat_request.force_model or "local-fast",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": event.get("delta") or ""},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
                elif name == "response.completed":
                    response = event.get("response")
                    finish = "stop"
                    if isinstance(response, dict):
                        finish = response.get("finish_reason") or "stop"
                    yield _openai_sse(
                        {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": chat_request.force_model or "local-fast",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        }
                    )
                    yield "data: [DONE]\n\n"
        except OrchestrationError as exc:
            yield _openai_sse(_openai_error_body(exc))
            yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def _openai_sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, default=str, separators=(',', ':'))}\n\n"


def _openai_error(exc: OrchestrationError, request_id_value: str | None) -> JSONResponse:
    body = _openai_error_body(exc)
    body["error"]["request_id"] = request_id_value
    return JSONResponse(status_code=400, content=body)


def _openai_error_body(exc: OrchestrationError) -> dict:
    return {
        "error": {
            "message": exc.message,
            "type": "einheri_error",
            "code": exc.code,
        }
    }
