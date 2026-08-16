from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from einheri.api.schemas import ChatMessage, Usage


class ProviderModel(BaseModel):
    name: str
    available: bool = True


class ProviderHealth(BaseModel):
    reachable: bool
    models: list[ProviderModel]
    error: str | None = None


class ProviderChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    num_ctx: int | None = None
    think: bool = False
    top_p: float | None = None
    top_k: int | None = None
    format: dict[str, Any] | str | None = None
    tools: list[dict[str, Any]] | None = None
    keep_alive: str | int | None = None


class ProviderToolCall(BaseModel):
    tool_call_id: str
    name: str
    arguments: dict[str, Any]


class ProviderChatResponse(BaseModel):
    model: str
    content: str
    finish_reason: str | None = None
    usage: Usage
    latency_ms: int
    prompt_eval_ms: int | None = None
    generation_ms: int | None = None
    load_ms: int | None = None
    provider_reported_total_ms: int | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    prompt_eval_duration_ms: int | None = None
    eval_duration_ms: int | None = None
    load_duration_ms: int | None = None
    total_duration_ms: int | None = None
    provider_request_id: str | None = None
    provider_reported_cost_usd: Decimal | None = None
    actual_cost_usd: Decimal | None = None
    tool_calls: list[ProviderToolCall] = Field(default_factory=list)
    raw: dict[str, Any] | None = None


class ProviderStreamEvent(BaseModel):
    type: Literal["response.started", "response.delta", "response.completed", "response.error"]
    delta: str | None = None
    response: ProviderChatResponse | None = None
    error_code: str | None = None
    message: str | None = None
    elapsed_ms: int | None = None


class ProviderEmbeddingRequest(BaseModel):
    model: str
    texts: list[str]
    keep_alive: str | int | None = None


class ProviderEmbeddingResponse(BaseModel):
    model: str
    embeddings: list[list[float]]
    dimension: int
    latency_ms: int
    raw: dict[str, Any] | None = None


class CloudProviderError(RuntimeError):
    code = "CLOUD_PROVIDER_ERROR"

    def __init__(self, message: str = "Cloud provider request failed") -> None:
        super().__init__(message)


class CloudGatewayUnavailable(CloudProviderError):
    code = "CLOUD_GATEWAY_UNAVAILABLE"


class CloudAuthFailed(CloudProviderError):
    code = "CLOUD_AUTH_FAILED"


class CloudRateLimited(CloudProviderError):
    code = "CLOUD_RATE_LIMITED"


class CloudTimeout(CloudProviderError):
    code = "CLOUD_TIMEOUT"


class CloudModelUnavailable(CloudProviderError):
    code = "CLOUD_MODEL_UNAVAILABLE"


class ProviderUnavailable(RuntimeError):
    pass


class ProviderTimeout(RuntimeError):
    pass


class ProviderInferenceError(RuntimeError):
    pass


class ProviderMalformedResponse(RuntimeError):
    pass


class ProviderEmptyResponse(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        finish_reason: str | None,
        thinking_chars: int,
        model: str,
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.thinking_chars = thinking_chars
        self.model = model


class ProviderReasoningOutputLeak(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        finish_reason: str | None,
        model: str,
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.model = model


class ChatProvider(Protocol):
    async def health(self) -> ProviderHealth: ...

    async def list_models(self) -> list[ProviderModel]: ...

    async def chat(self, request: ProviderChatRequest) -> ProviderChatResponse: ...

    def chat_stream(self, request: ProviderChatRequest) -> AsyncIterator[ProviderStreamEvent]: ...

    async def close(self) -> None: ...


class EmbeddingProvider(Protocol):
    async def embed(self, request: ProviderEmbeddingRequest) -> ProviderEmbeddingResponse: ...

    async def list_models(self) -> list[ProviderModel]: ...
