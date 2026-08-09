from __future__ import annotations

import json
import time
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from valhalla_ai.api.schemas import Usage
from valhalla_ai.providers.base import (
    CloudAuthFailed,
    CloudGatewayUnavailable,
    CloudModelUnavailable,
    CloudProviderError,
    CloudRateLimited,
    CloudTimeout,
    ProviderChatRequest,
    ProviderChatResponse,
    ProviderHealth,
    ProviderMalformedResponse,
    ProviderModel,
)


class LiteLLMProvider:
    def __init__(self, gateway_url: str, gateway_key: str, timeout_seconds: float) -> None:
        timeout = httpx.Timeout(
            timeout_seconds,
            connect=min(5.0, timeout_seconds),
            read=timeout_seconds,
            write=min(30.0, timeout_seconds),
            pool=5.0,
        )
        self._client = httpx.AsyncClient(
            base_url=gateway_url.rstrip("/"),
            timeout=timeout,
            headers={"Authorization": f"Bearer {gateway_key}"},
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> ProviderHealth:
        try:
            models = await self.list_models()
        except CloudProviderError as exc:
            return ProviderHealth(reachable=False, models=[], error=str(exc))
        return ProviderHealth(reachable=True, models=models)

    async def list_models(self) -> list[ProviderModel]:
        try:
            response = await self._client.get("/v1/models")
            response.raise_for_status()
            payload = response.json()
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise CloudGatewayUnavailable("LiteLLM gateway is unavailable") from exc
        except httpx.TimeoutException as exc:
            raise CloudTimeout("Timed out while checking LiteLLM gateway") from exc
        except httpx.HTTPStatusError as exc:
            raise _cloud_error_from_status(exc.response.status_code) from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise CloudProviderError("LiteLLM returned malformed model-list JSON") from exc

        data = payload.get("data")
        if not isinstance(data, list):
            raise CloudProviderError("LiteLLM model list did not include data")
        models: list[ProviderModel] = []
        for item in data:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                models.append(ProviderModel(name=item["id"], available=True))
        return models

    async def chat(self, request: ProviderChatRequest) -> ProviderChatResponse:
        started = time.perf_counter()
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [message.model_dump() for message in request.messages],
            "stream": False,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        try:
            response = await self._client.post("/v1/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise CloudGatewayUnavailable("LiteLLM gateway is unavailable") from exc
        except httpx.TimeoutException as exc:
            raise CloudTimeout("Timed out during LiteLLM inference") from exc
        except httpx.HTTPStatusError as exc:
            raise _cloud_error_from_status(exc.response.status_code) from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise ProviderMalformedResponse("LiteLLM returned malformed JSON") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        return normalize_chat_response(body, request.model, latency_ms, response.headers)


def normalize_chat_response(
    body: dict[str, Any],
    requested_model: str,
    latency_ms: int,
    headers: httpx.Headers | dict[str, str] | None = None,
) -> ProviderChatResponse:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderMalformedResponse("LiteLLM response did not include choices")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ProviderMalformedResponse("LiteLLM response did not include message.content")

    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("completion_tokens"))
    total_tokens = _safe_int(usage.get("total_tokens"))
    provider_reported_cost = _extract_provider_reported_cost(body, headers)
    provider_request_id = body.get("id") if isinstance(body.get("id"), str) else None
    if headers and not provider_request_id:
        provider_request_id = headers.get("x-request-id") or headers.get("x-litellm-request-id")
    model = body.get("model") if isinstance(body.get("model"), str) else requested_model
    return ProviderChatResponse(
        model=model,
        content=message["content"],
        finish_reason=first.get("finish_reason")
        if isinstance(first.get("finish_reason"), str)
        else None,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        latency_ms=latency_ms,
        provider_request_id=provider_request_id,
        provider_reported_cost_usd=provider_reported_cost,
        actual_cost_usd=None,
        raw=body,
    )


def _safe_int(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def _extract_provider_reported_cost(
    body: dict[str, Any],
    headers: httpx.Headers | dict[str, str] | None,
) -> Decimal | None:
    hidden = body.get("_hidden_params") if isinstance(body.get("_hidden_params"), dict) else {}
    cost_sources = [
        body.get("response_cost"),
        body.get("cost"),
        hidden.get("response_cost"),
    ]
    if headers:
        cost_sources.extend(
            [
                headers.get("x-litellm-response-cost"),
                headers.get("x-litellm-cost"),
                headers.get("x-response-cost"),
            ]
        )
    for value in cost_sources:
        if value is None:
            continue
        cost = _to_cost_decimal(value)
        if cost < 0:
            raise ProviderMalformedResponse("LiteLLM returned a negative response cost")
        return cost
    return None


def _to_cost_decimal(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ProviderMalformedResponse("LiteLLM returned a malformed response cost")
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ProviderMalformedResponse("LiteLLM returned a malformed response cost") from exc


def _cloud_error_from_status(status_code: int) -> CloudProviderError:
    if status_code in {401, 403}:
        return CloudAuthFailed("LiteLLM gateway authentication failed")
    if status_code == 404:
        return CloudModelUnavailable("Requested LiteLLM model alias is unavailable")
    if status_code == 429:
        return CloudRateLimited("LiteLLM or upstream provider rate limited the request")
    if 500 <= status_code < 600:
        return CloudGatewayUnavailable("LiteLLM gateway returned a server error")
    return CloudProviderError("LiteLLM provider request failed")
