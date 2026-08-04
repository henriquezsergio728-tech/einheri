from __future__ import annotations

import logging
import time
from datetime import UTC, datetime

from valhalla_ai.api.schemas import ChatRequest, ChatResponse, ModelsResponse, RoutingInfo, Timing
from valhalla_ai.config import Settings
from valhalla_ai.orchestration.router import DeterministicRouter, RouteDecision, UnknownModelAlias
from valhalla_ai.providers.base import (
    ChatProvider,
    ProviderChatRequest,
    ProviderEmptyResponse,
    ProviderInferenceError,
    ProviderReasoningOutputLeak,
    ProviderTimeout,
    ProviderUnavailable,
)
from valhalla_ai.storage.repository import TelemetryRepository
from valhalla_ai.telemetry.models import TelemetryRecord

logger = logging.getLogger(__name__)


class OrchestrationError(RuntimeError):
    def __init__(self, code: str, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class OrchestrationService:
    def __init__(
        self,
        settings: Settings,
        provider: ChatProvider,
        telemetry: TelemetryRepository,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.telemetry = telemetry
        self.router = DeterministicRouter(settings)

    async def route_prompt(
        self,
        prompt: str,
        task_type: str | None,
        force_model: str | None,
        message_count: int = 1,
    ) -> RouteDecision:
        try:
            return self.router.route(
                prompt=prompt,
                task_type=task_type,
                force_model=force_model,
                message_count=message_count,
            )
        except UnknownModelAlias as exc:
            raise OrchestrationError(
                "INVALID_REQUEST",
                "Unknown local model alias. Supported values are local-fast and local-general.",
                {"force_model": force_model},
            ) from exc

    async def models(self) -> ModelsResponse:
        configured = self.settings.model_aliases
        health = await self.provider.health()
        available = {model.name for model in health.models} if health.reachable else set()
        return ModelsResponse(
            profile=self.settings.profile,
            models=[
                {
                    "alias": alias,
                    "provider": "ollama",
                    "model": model,
                    "available": model in available,
                }
                for alias, model in configured.items()
            ],
        )

    async def chat(self, request: ChatRequest, request_id: str) -> ChatResponse:
        started = time.perf_counter()
        prompt = "\n".join(message.content for message in request.messages)
        self._validate_limits(request, prompt)
        decision = await self.route_prompt(
            prompt,
            request.task_type,
            request.force_model,
            len(request.messages),
        )
        status = "success"
        error_code: str | None = None
        error_message: str | None = None
        response_content: str | None = None
        provider_ms: int | None = None
        usage_prompt: int | None = None
        usage_completion: int | None = None
        usage_total: int | None = None

        try:
            await self._ensure_model_available(decision.selected_model)
            provider_response = await self.provider.chat(
                ProviderChatRequest(
                    model=decision.selected_model,
                    messages=request.messages,
                    temperature=(
                        request.temperature if "temperature" in request.model_fields_set else None
                    ),
                    max_tokens=request.max_tokens,
                )
            )
            provider_ms = provider_response.latency_ms
            response_content = provider_response.content
            usage_prompt = provider_response.usage.prompt_tokens
            usage_completion = provider_response.usage.completion_tokens
            usage_total = provider_response.usage.total_tokens
            total_ms = int((time.perf_counter() - started) * 1000)
            result = ChatResponse(
                request_id=request_id,
                model_alias=decision.selected_alias,
                model=decision.selected_model,
                provider="ollama",
                content=provider_response.content,
                finish_reason=provider_response.finish_reason,
                usage=provider_response.usage,
                timing=Timing(total_ms=total_ms, provider_ms=provider_ms),
                routing=RoutingInfo(
                    complexity_score=decision.complexity_score,
                    reason=decision.reason,
                    forced=decision.forced,
                ),
            )
            return result
        except ProviderUnavailable as exc:
            status, error_code, error_message = "error", "OLLAMA_UNAVAILABLE", str(exc)
            raise OrchestrationError(
                error_code, error_message, {"model": decision.selected_model}
            ) from exc
        except ProviderTimeout as exc:
            status, error_code, error_message = "error", "INFERENCE_TIMEOUT", str(exc)
            raise OrchestrationError(
                error_code, error_message, {"model": decision.selected_model}
            ) from exc
        except ProviderInferenceError as exc:
            status, error_code, error_message = "error", "INFERENCE_FAILED", str(exc)
            raise OrchestrationError(
                error_code, error_message, {"model": decision.selected_model}
            ) from exc
        except ProviderEmptyResponse as exc:
            code = "OUTPUT_TRUNCATED" if exc.finish_reason == "length" else "EMPTY_MODEL_RESPONSE"
            status, error_code, error_message = "error", code, str(exc)
            raise OrchestrationError(
                code,
                str(exc),
                {
                    "model": decision.selected_model,
                    "finish_reason": exc.finish_reason,
                    "thinking_chars": exc.thinking_chars,
                },
            ) from exc
        except ProviderReasoningOutputLeak as exc:
            status = "error"
            error_code = "REASONING_OUTPUT_LEAK"
            error_message = str(exc)
            raise OrchestrationError(
                error_code,
                error_message,
                {
                    "model": decision.selected_model,
                    "finish_reason": exc.finish_reason,
                },
            ) from exc
        except OrchestrationError as exc:
            status, error_code, error_message = "error", exc.code, exc.message
            raise
        finally:
            total_ms = int((time.perf_counter() - started) * 1000)
            self._record_telemetry(
                TelemetryRecord(
                    request_id=request_id,
                    created_at=datetime.now(UTC).isoformat(),
                    profile=self.settings.profile,
                    task_type=request.task_type,
                    selected_alias=decision.selected_alias,
                    provider="ollama",
                    model=decision.selected_model,
                    complexity_score=decision.complexity_score,
                    route_reason=decision.reason,
                    forced_model=request.force_model,
                    status=status,
                    prompt_chars=len(prompt),
                    message_count=len(request.messages),
                    prompt_tokens=usage_prompt,
                    completion_tokens=usage_completion,
                    total_tokens=usage_total,
                    provider_latency_ms=provider_ms,
                    total_latency_ms=total_ms,
                    error_code=error_code,
                    error_message=error_message,
                    metadata=request.metadata,
                    prompt_content=prompt,
                    response_content=response_content,
                )
            )
            logger.info(
                "ai_request_complete",
                extra={
                    "request_id": request_id,
                    "route": decision.selected_alias,
                    "model": decision.selected_model,
                    "provider": "ollama",
                    "status": status,
                    "latency": total_ms,
                },
            )

    async def _ensure_model_available(self, model_name: str) -> None:
        health = await self.provider.health()
        if not health.reachable:
            raise ProviderUnavailable(health.error or "Ollama is not reachable")
        available = {model.name for model in health.models}
        if model_name not in available:
            raise OrchestrationError(
                "MODEL_UNAVAILABLE",
                "The selected local model is not installed.",
                {"model": model_name},
            )

    def _validate_limits(self, request: ChatRequest, prompt: str) -> None:
        if len(request.messages) > self.settings.limits.max_messages:
            raise OrchestrationError("INVALID_REQUEST", "Too many messages in request")
        if len(prompt) > self.settings.limits.max_prompt_chars:
            raise OrchestrationError("INVALID_REQUEST", "Prompt is too large")
        for message in request.messages:
            if len(message.content) > self.settings.limits.max_message_chars:
                raise OrchestrationError("INVALID_REQUEST", "A message exceeds the size limit")
        if request.max_tokens and request.max_tokens > self.settings.limits.max_tokens_limit:
            raise OrchestrationError("INVALID_REQUEST", "max_tokens exceeds the configured limit")

    def _record_telemetry(self, telemetry: TelemetryRecord) -> None:
        try:
            self.telemetry.record(telemetry)
        except Exception as exc:  # pragma: no cover - intentionally defensive
            logger.warning("telemetry_record_failed", extra={"error": str(exc)})
