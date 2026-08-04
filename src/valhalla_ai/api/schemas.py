from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ErrorCode = Literal[
    "INVALID_REQUEST",
    "OLLAMA_UNAVAILABLE",
    "MODEL_UNAVAILABLE",
    "INFERENCE_TIMEOUT",
    "INFERENCE_FAILED",
    "OUTPUT_TRUNCATED",
    "EMPTY_MODEL_RESPONSE",
    "REASONING_OUTPUT_LEAK",
    "DATABASE_ERROR",
    "OFFLINE_POLICY_VIOLATION",
    "INTERNAL_ERROR",
]

MessageRole = Literal["system", "user", "assistant"]
ModelAlias = Literal["local-fast", "local-general"]


class ErrorBody(BaseModel):
    code: ErrorCode
    message: str
    request_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class ChatMessage(BaseModel):
    role: MessageRole
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message content cannot be blank")
        return value


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1)
    task_type: str | None = Field(default=None, max_length=64)
    force_model: str | None = None

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt cannot be blank")
        return value


class RouteResponse(BaseModel):
    selected_alias: ModelAlias
    selected_model: str
    reason: str
    complexity_score: int
    forced: bool


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)
    task_type: str | None = Field(default=None, max_length=64)
    force_model: str | None = None
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int | None = Field(default=1000, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def metadata_is_object(self) -> ChatRequest:
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be an object")
        return self


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class Timing(BaseModel):
    total_ms: int
    provider_ms: int | None = None


class RoutingInfo(BaseModel):
    complexity_score: int
    reason: str
    forced: bool


class ChatResponse(BaseModel):
    request_id: str
    model_alias: ModelAlias
    model: str
    provider: Literal["ollama"]
    content: str
    finish_reason: str | None = None
    usage: Usage
    timing: Timing
    routing: RoutingInfo


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: Literal["valhalla-ai"]
    profile: Literal["offline"]


class OllamaReady(BaseModel):
    reachable: bool
    models: dict[str, bool]


class DatabaseReady(BaseModel):
    writable: bool


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    ollama: OllamaReady
    database: DatabaseReady


class ModelInfo(BaseModel):
    alias: ModelAlias
    provider: Literal["ollama"]
    model: str
    available: bool


class ModelsResponse(BaseModel):
    profile: Literal["offline"]
    models: list[ModelInfo]
