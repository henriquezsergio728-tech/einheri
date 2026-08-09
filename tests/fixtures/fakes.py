from __future__ import annotations

from decimal import Decimal

from valhalla_ai.api.schemas import Usage
from valhalla_ai.providers.base import (
    CloudProviderError,
    ProviderChatRequest,
    ProviderChatResponse,
    ProviderEmptyResponse,
    ProviderHealth,
    ProviderModel,
    ProviderReasoningOutputLeak,
    ProviderTimeout,
    ProviderUnavailable,
)


class FakeProvider:
    def __init__(
        self,
        *,
        reachable: bool = True,
        models: list[str] | None = None,
        timeout: bool = False,
        empty: bool = False,
        reasoning_leak: bool = False,
    ) -> None:
        self.reachable = reachable
        self.model_names = models or ["qwen3:4b-instruct", "qwen3:8b"]
        self.timeout = timeout
        self.empty = empty
        self.reasoning_leak = reasoning_leak

    async def health(self) -> ProviderHealth:
        if not self.reachable:
            return ProviderHealth(reachable=False, models=[], error="offline")
        return ProviderHealth(
            reachable=True,
            models=[ProviderModel(name=name) for name in self.model_names],
        )

    async def list_models(self) -> list[ProviderModel]:
        if not self.reachable:
            raise ProviderUnavailable("offline")
        return [ProviderModel(name=name) for name in self.model_names]

    async def chat(self, request: ProviderChatRequest) -> ProviderChatResponse:
        if self.timeout:
            raise ProviderTimeout("timeout")
        if self.empty:
            raise ProviderEmptyResponse(
                "Ollama exhausted the generation budget before producing visible content.",
                finish_reason="length",
                thinking_chars=12,
                model=request.model,
            )
        if self.reasoning_leak:
            raise ProviderReasoningOutputLeak(
                "Ollama returned visible internal reasoning instead of a final assistant response.",
                finish_reason="length",
                model=request.model,
            )
        if not self.reachable:
            raise ProviderUnavailable("offline")
        return ProviderChatResponse(
            model=request.model,
            content=f"answer from {request.model}",
            finish_reason="stop",
            usage=Usage(prompt_tokens=3, completion_tokens=4, total_tokens=7),
            latency_ms=12,
        )

    async def close(self) -> None:
        return None


class FakeCloudProvider(FakeProvider):
    def __init__(
        self,
        *,
        reachable: bool = True,
        models: list[str] | None = None,
        provider_reported_cost_usd: Decimal | float | None = None,
        actual_cost_usd: Decimal | float | None = None,
        fail: bool = False,
    ) -> None:
        super().__init__(reachable=reachable, models=models or ["cloud-fast", "cloud-expert"])
        reported_cost = (
            provider_reported_cost_usd
            if provider_reported_cost_usd is not None
            else actual_cost_usd
        )
        self.provider_reported_cost_usd = (
            Decimal(str(reported_cost)) if reported_cost is not None else None
        )
        self.fail = fail
        self.requests: list[ProviderChatRequest] = []

    async def chat(self, request: ProviderChatRequest) -> ProviderChatResponse:
        self.requests.append(request)
        if self.fail:
            raise CloudProviderError("synthetic cloud failure")
        response = await super().chat(request)
        return response.model_copy(
            update={
                "content": f"cloud answer from {request.model}",
                "provider_request_id": "cloud-req-1",
                "provider_reported_cost_usd": self.provider_reported_cost_usd,
                "actual_cost_usd": None,
            }
        )
