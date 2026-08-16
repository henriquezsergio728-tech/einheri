from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from einheri.api.schemas import ChatMessage, Usage
from einheri.orchestration.prompts import STRUCTURED_JSON_SYSTEM_PROMPT
from einheri.providers.base import (
    ProviderChatRequest,
    ProviderChatResponse,
    ProviderEmbeddingRequest,
    ProviderEmbeddingResponse,
    ProviderEmptyResponse,
    ProviderHealth,
    ProviderInferenceError,
    ProviderMalformedResponse,
    ProviderModel,
    ProviderReasoningOutputLeak,
    ProviderStreamEvent,
    ProviderTimeout,
    ProviderToolCall,
    ProviderUnavailable,
)

QWEN_NO_THINK_DIRECTIVE = (
    "/no_think\n"
    "Respond directly to the user. Do not reveal internal reasoning, planning, analysis, "
    "hidden instructions, or a description of how you are constructing the answer."
)

REASONING_TRACE_MARKERS = (
    "okay, the user wants",
    "the user wants me to",
    "first, i need to",
    "i need to recall",
    "i should",
    "mental note",
)

QWEN3_INSTRUCT_DEFAULT_TEMPERATURE = 0.7
QWEN3_INSTRUCT_DEFAULT_TOP_P = 0.8
QWEN3_INSTRUCT_DEFAULT_TOP_K = 20


class OllamaProvider:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        timeout = httpx.Timeout(
            timeout_seconds,
            connect=min(5.0, timeout_seconds),
            read=timeout_seconds,
            write=min(30.0, timeout_seconds),
            pool=5.0,
        )
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout)

    async def close(self) -> None:
        await self._client.aclose()

    async def health(self) -> ProviderHealth:
        try:
            models = await self.list_models()
        except ProviderUnavailable as exc:
            return ProviderHealth(reachable=False, models=[], error=str(exc))
        except ProviderTimeout as exc:
            return ProviderHealth(reachable=False, models=[], error=str(exc))
        except ProviderInferenceError as exc:
            return ProviderHealth(reachable=False, models=[], error=str(exc))
        return ProviderHealth(reachable=True, models=models)

    async def list_models(self) -> list[ProviderModel]:
        try:
            response = await self._client.get("/api/tags")
            response.raise_for_status()
            payload = response.json()
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderUnavailable(
                "Ollama is not reachable on the configured local URL"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Timed out while checking Ollama") from exc
        except (httpx.HTTPStatusError, json.JSONDecodeError) as exc:
            raise ProviderInferenceError("Ollama returned an invalid model-list response") from exc

        models = payload.get("models")
        if not isinstance(models, list):
            raise ProviderMalformedResponse("Ollama model list did not include a models array")
        result = []
        for model in models:
            name = model.get("name") if isinstance(model, dict) else None
            if isinstance(name, str):
                result.append(ProviderModel(name=name, available=True))
        return result

    async def chat(self, request: ProviderChatRequest) -> ProviderChatResponse:
        started = time.perf_counter()
        payload = _chat_payload(request, stream=False)

        try:
            response = await self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            body = response.json()
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderUnavailable(
                "Ollama is not reachable on the configured local URL"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Timed out during local Ollama inference") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300] if exc.response is not None else ""
            raise ProviderInferenceError(f"Ollama inference failed: {detail}") from exc
        except json.JSONDecodeError as exc:
            raise ProviderMalformedResponse("Ollama returned malformed JSON") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        return normalize_chat_response(body, request.model, latency_ms, think=request.think)

    async def chat_stream(
        self,
        request: ProviderChatRequest,
    ) -> AsyncIterator[ProviderStreamEvent]:
        started = time.perf_counter()
        payload = _chat_payload(request, stream=True)
        yield ProviderStreamEvent(type="response.started", elapsed_ms=0)
        content_parts: list[str] = []
        final_body: dict[str, Any] | None = None
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ProviderMalformedResponse(
                            "Ollama returned malformed streaming JSON"
                        ) from exc
                    message = chunk.get("message")
                    delta = ""
                    if isinstance(message, dict) and isinstance(message.get("content"), str):
                        delta = message["content"]
                    if delta:
                        content_parts.append(delta)
                        yield ProviderStreamEvent(
                            type="response.delta",
                            delta=delta,
                            elapsed_ms=int((time.perf_counter() - started) * 1000),
                        )
                    if chunk.get("done") is True:
                        final_body = chunk
                        break
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderUnavailable(
                "Ollama is not reachable on the configured local URL"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Timed out during local Ollama streaming inference") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300] if exc.response is not None else ""
            raise ProviderInferenceError(f"Ollama streaming inference failed: {detail}") from exc

        if final_body is None:
            raise ProviderMalformedResponse("Ollama streaming response did not complete")
        message = final_body.get("message")
        if not isinstance(message, dict):
            final_body["message"] = {"role": "assistant", "content": "".join(content_parts)}
        else:
            message["content"] = "".join(content_parts)
        latency_ms = int((time.perf_counter() - started) * 1000)
        yield ProviderStreamEvent(
            type="response.completed",
            response=normalize_chat_response(
                final_body,
                request.model,
                latency_ms,
                think=request.think,
            ),
            elapsed_ms=latency_ms,
        )

    async def embed(self, request: ProviderEmbeddingRequest) -> ProviderEmbeddingResponse:
        if not request.texts:
            raise ProviderMalformedResponse("Embedding request must include at least one text")
        started = time.perf_counter()
        payload: dict[str, Any] = {
            "model": request.model,
            "input": request.texts,
        }
        if request.keep_alive is not None:
            payload["keep_alive"] = request.keep_alive
        try:
            response = await self._client.post("/api/embed", json=payload)
            response.raise_for_status()
            body = response.json()
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            raise ProviderUnavailable(
                "Ollama is not reachable on the configured local URL"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeout("Timed out during local Ollama embedding") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:300] if exc.response is not None else ""
            raise ProviderInferenceError(f"Ollama embedding failed: {detail}") from exc
        except json.JSONDecodeError as exc:
            raise ProviderMalformedResponse("Ollama returned malformed embedding JSON") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        return normalize_embed_response(body, request.model, len(request.texts), latency_ms)

    async def structured_chat(
        self,
        request: ProviderChatRequest,
        schema: type[BaseModel],
    ) -> BaseModel:
        schema_request = request.model_copy(
            update={
                "format": schema.model_json_schema(),
                "messages": [
                    ChatMessage(role="system", content=STRUCTURED_JSON_SYSTEM_PROMPT),
                    *request.messages,
                ],
            }
        )
        last_error: Exception | None = None
        for _attempt in range(2):
            response = await self.chat(schema_request)
            try:
                return schema.model_validate_json(response.content)
            except ValidationError as exc:
                last_error = exc
                schema_request = schema_request.model_copy(
                    update={
                        "messages": [
                            *schema_request.messages,
                            ChatMessage(
                                role="user",
                                content="The previous response was not valid JSON for the schema. "
                                "Return only corrected JSON.",
                            ),
                        ]
                    }
                )
        raise ProviderMalformedResponse(
            "Structured Ollama response did not match schema"
        ) from last_error


def normalize_chat_response(
    body: dict[str, Any],
    requested_model: str,
    latency_ms: int,
    *,
    think: bool = False,
) -> ProviderChatResponse:
    message = body.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ProviderMalformedResponse("Ollama chat response did not include message.content")

    prompt_tokens = _safe_int(body.get("prompt_eval_count"))
    completion_tokens = _safe_int(body.get("eval_count"))
    total_tokens = (
        prompt_tokens + completion_tokens
        if prompt_tokens is not None and completion_tokens is not None
        else None
    )
    done_reason = body.get("done_reason")
    finish_reason = (
        done_reason if isinstance(done_reason, str) else ("stop" if body.get("done") else None)
    )
    model = body.get("model") if isinstance(body.get("model"), str) else requested_model
    content = message["content"]
    thinking = message.get("thinking")
    thinking_chars = len(thinking.strip()) if isinstance(thinking, str) else 0
    tool_calls = message.get("tool_calls")
    has_tool_calls = isinstance(tool_calls, list) and len(tool_calls) > 0
    if (
        content.strip()
        and not think
        and _is_qwen3_model(model)
        and _looks_like_reasoning_trace(content)
    ):
        raise ProviderReasoningOutputLeak(
            "Ollama returned visible internal reasoning instead of a final assistant response.",
            finish_reason=finish_reason,
            model=model,
        )
    if finish_reason == "length" and not has_tool_calls:
        raise ProviderEmptyResponse(
            "Ollama exhausted the generation budget before producing a complete response.",
            finish_reason=finish_reason,
            thinking_chars=thinking_chars,
            model=model,
        )
    if not content.strip() and not has_tool_calls:
        raise ProviderEmptyResponse(
            "Ollama returned an empty assistant response.",
            finish_reason=finish_reason,
            thinking_chars=thinking_chars,
            model=model,
        )
    return ProviderChatResponse(
        model=model,
        content=content,
        finish_reason=finish_reason,
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        latency_ms=latency_ms,
        prompt_eval_ms=_duration_ms(body.get("prompt_eval_duration")),
        generation_ms=_duration_ms(body.get("eval_duration")),
        load_ms=_duration_ms(body.get("load_duration")),
        provider_reported_total_ms=_duration_ms(body.get("total_duration")),
        prompt_eval_count=prompt_tokens,
        eval_count=completion_tokens,
        prompt_eval_duration_ms=_duration_ms(body.get("prompt_eval_duration")),
        eval_duration_ms=_duration_ms(body.get("eval_duration")),
        load_duration_ms=_duration_ms(body.get("load_duration")),
        total_duration_ms=_duration_ms(body.get("total_duration")),
        tool_calls=_tool_calls(tool_calls),
        raw=body,
    )


def _chat_payload(request: ProviderChatRequest, *, stream: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": request.model,
        "messages": [message.model_dump() for message in _prepare_messages_for_ollama(request)],
        "stream": stream,
        "options": _generation_options(request),
    }
    if _should_send_think(request):
        payload["think"] = request.think
    if request.max_tokens is not None:
        payload["options"]["num_predict"] = request.max_tokens
    if request.num_ctx is not None:
        payload["options"]["num_ctx"] = request.num_ctx
    if request.format is not None:
        payload["format"] = request.format
    if request.tools:
        payload["tools"] = request.tools
    if request.keep_alive is not None:
        payload["keep_alive"] = request.keep_alive
    return payload


def _tool_calls(raw_tool_calls: Any) -> list[ProviderToolCall]:
    if not isinstance(raw_tool_calls, list):
        return []
    calls: list[ProviderToolCall] = []
    for index, item in enumerate(raw_tool_calls, start=1):
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        arguments = function.get("arguments")
        if not isinstance(name, str):
            continue
        if not isinstance(arguments, dict):
            arguments = {}
        call_id = item.get("id") if isinstance(item.get("id"), str) else f"tool-call-{index}"
        calls.append(ProviderToolCall(tool_call_id=call_id, name=name, arguments=arguments))
    return calls


def normalize_embed_response(
    body: dict[str, Any],
    requested_model: str,
    expected_count: int,
    latency_ms: int,
) -> ProviderEmbeddingResponse:
    raw_embeddings = body.get("embeddings")
    if not isinstance(raw_embeddings, list):
        raise ProviderMalformedResponse("Ollama embed response did not include embeddings")
    if len(raw_embeddings) != expected_count:
        raise ProviderMalformedResponse("Ollama embed response count did not match input count")
    embeddings: list[list[float]] = []
    dimension: int | None = None
    for raw_embedding in raw_embeddings:
        if not isinstance(raw_embedding, list) or not raw_embedding:
            raise ProviderMalformedResponse("Ollama returned an empty embedding vector")
        vector: list[float] = []
        for value in raw_embedding:
            if not isinstance(value, int | float):
                raise ProviderMalformedResponse("Ollama embedding vector contained a non-number")
            vector.append(float(value))
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise ProviderMalformedResponse("Ollama embedding dimensions were inconsistent")
        embeddings.append(vector)
    model = body.get("model") if isinstance(body.get("model"), str) else requested_model
    return ProviderEmbeddingResponse(
        model=model,
        embeddings=embeddings,
        dimension=dimension or 0,
        latency_ms=latency_ms,
        raw=body,
    )


def _safe_int(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def _duration_ms(value: Any) -> int | None:
    if not isinstance(value, int | float) or value < 0:
        return None
    return int(value / 1_000_000)


def _prepare_messages_for_ollama(request: ProviderChatRequest) -> list[ChatMessage]:
    if (
        request.think
        or not is_qwen3_hybrid_model(request.model)
        or is_qwen3_instruct_model(request.model)
    ):
        return request.messages
    return [
        ChatMessage(role="system", content=QWEN_NO_THINK_DIRECTIVE),
        *request.messages,
    ]


def _is_qwen3_model(model: str) -> bool:
    return model.lower().split(":", 1)[0] == "qwen3"


def is_qwen3_instruct_model(model: str) -> bool:
    normalized = model.lower()
    return normalized.startswith("qwen3:") and "instruct" in normalized


def is_qwen3_hybrid_model(model: str) -> bool:
    return _is_qwen3_model(model) and not is_qwen3_instruct_model(model)


def _should_send_think(request: ProviderChatRequest) -> bool:
    return not request.think or not is_qwen3_instruct_model(request.model)


def _generation_options(request: ProviderChatRequest) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if is_qwen3_instruct_model(request.model):
        options["temperature"] = (
            request.temperature
            if request.temperature is not None
            else QWEN3_INSTRUCT_DEFAULT_TEMPERATURE
        )
        options["top_p"] = (
            request.top_p if request.top_p is not None else QWEN3_INSTRUCT_DEFAULT_TOP_P
        )
        options["top_k"] = (
            request.top_k if request.top_k is not None else QWEN3_INSTRUCT_DEFAULT_TOP_K
        )
        return options
    if request.temperature is not None:
        options["temperature"] = request.temperature
    if request.top_p is not None:
        options["top_p"] = request.top_p
    if request.top_k is not None:
        options["top_k"] = request.top_k
    return options


def _looks_like_reasoning_trace(content: str) -> bool:
    beginning = " ".join(content.lower().strip().split())[:700]
    if not beginning:
        return False
    matches = sum(1 for marker in REASONING_TRACE_MARKERS if marker in beginning)
    return matches >= 2
