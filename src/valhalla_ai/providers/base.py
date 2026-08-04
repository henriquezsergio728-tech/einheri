from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel

from valhalla_ai.api.schemas import ChatMessage, Usage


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
    think: bool = False
    top_p: float | None = None
    top_k: int | None = None
    format: dict[str, Any] | str | None = None


class ProviderChatResponse(BaseModel):
    model: str
    content: str
    finish_reason: str | None = None
    usage: Usage
    latency_ms: int
    raw: dict[str, Any] | None = None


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

    async def close(self) -> None: ...
