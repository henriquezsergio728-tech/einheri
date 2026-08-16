from __future__ import annotations

import json

import httpx
import pytest

from einheri.api.schemas import ChatMessage
from einheri.providers.base import (
    ProviderChatRequest,
    ProviderEmbeddingRequest,
    ProviderEmptyResponse,
    ProviderMalformedResponse,
    ProviderReasoningOutputLeak,
    ProviderUnavailable,
)
from einheri.providers.ollama import (
    OllamaProvider,
    normalize_chat_response,
    normalize_embed_response,
)


def test_normalizes_ollama_chat_response():
    response = normalize_chat_response(
        {
            "model": "qwen3:4b-instruct",
            "message": {"role": "assistant", "content": "hello"},
            "done": True,
            "prompt_eval_count": 2,
            "eval_count": 3,
        },
        "qwen3:4b-instruct",
        10,
    )
    assert response.content == "hello"
    assert response.usage.total_tokens == 5
    assert response.finish_reason == "stop"


def test_normalizes_optional_ollama_timing_metadata():
    response = normalize_chat_response(
        {
            "model": "qwen3:4b-instruct",
            "message": {"role": "assistant", "content": "hello"},
            "done": True,
            "prompt_eval_count": 2,
            "eval_count": 3,
            "prompt_eval_duration": 1_500_000,
            "eval_duration": 2_250_000,
            "load_duration": 500_000,
            "total_duration": 4_500_000,
        },
        "qwen3:4b-instruct",
        10,
    )

    assert response.prompt_eval_ms == 1
    assert response.generation_ms == 2
    assert response.load_ms == 0
    assert response.provider_reported_total_ms == 4
    assert response.prompt_eval_count == 2
    assert response.eval_count == 3
    assert response.prompt_eval_duration_ms == 1
    assert response.eval_duration_ms == 2
    assert response.load_duration_ms == 0
    assert response.total_duration_ms == 4


def test_ignores_missing_or_malformed_ollama_timing_metadata():
    response = normalize_chat_response(
        {
            "model": "qwen3:4b-instruct",
            "message": {"role": "assistant", "content": "hello"},
            "done": True,
            "prompt_eval_duration": "later",
            "eval_duration": -1,
        },
        "qwen3:4b-instruct",
        10,
    )

    assert response.prompt_eval_ms is None
    assert response.generation_ms is None
    assert response.load_ms is None
    assert response.provider_reported_total_ms is None


def test_rejects_malformed_ollama_response():
    with pytest.raises(ProviderMalformedResponse):
        normalize_chat_response({"message": {}}, "qwen3:8b", 1)


def test_rejects_thinking_only_truncated_response():
    with pytest.raises(ProviderEmptyResponse) as exc_info:
        normalize_chat_response(
            {
                "model": "qwen3:8b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "thinking": "still reasoning",
                },
                "done": True,
                "done_reason": "length",
                "eval_count": 400,
            },
            "qwen3:8b",
            1,
        )
    assert exc_info.value.finish_reason == "length"
    assert exc_info.value.thinking_chars > 0


def test_rejects_nonempty_truncated_response():
    with pytest.raises(ProviderEmptyResponse) as exc_info:
        normalize_chat_response(
            {
                "model": "qwen3:4b-instruct",
                "message": {
                    "role": "assistant",
                    "content": "This starts as a direct answer but does not finish.",
                },
                "done": True,
                "done_reason": "length",
                "eval_count": 400,
            },
            "qwen3:4b-instruct",
            1,
            think=False,
        )
    assert exc_info.value.finish_reason == "length"


def test_rejects_visible_reasoning_trace_for_qwen3():
    with pytest.raises(ProviderReasoningOutputLeak) as exc_info:
        normalize_chat_response(
            {
                "model": "qwen3:8b",
                "message": {
                    "role": "assistant",
                    "content": (
                        "Okay, the user wants me to explain the CAP theorem. "
                        "First, I need to recall the core concepts and decide how to answer."
                    ),
                },
                "done": True,
                "done_reason": "length",
            },
            "qwen3:8b",
            1,
            think=False,
        )
    assert exc_info.value.finish_reason == "length"


def test_allows_ordinary_direct_answer_for_qwen3():
    response = normalize_chat_response(
        {
            "model": "qwen3:4b-instruct",
            "message": {
                "role": "assistant",
                "content": (
                    "CAP says a distributed system must trade off consistency and availability "
                    "during a network partition."
                ),
            },
            "done": True,
        },
        "qwen3:4b-instruct",
        1,
        think=False,
    )
    assert response.content.startswith("CAP says")


@pytest.mark.asyncio
async def test_provider_maps_connection_error():
    async def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope")

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    with pytest.raises(ProviderUnavailable):
        await provider.list_models()
    await provider.close()


@pytest.mark.asyncio
async def test_qwen3_instruct_request_is_plain_direct_chat():
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        payload = json.loads(request.content)
        assert payload["think"] is False
        assert payload["stream"] is False
        assert payload["messages"] == [{"role": "user", "content": "hi"}]
        assert payload["options"]["temperature"] == 0.7
        assert payload["options"]["top_p"] == 0.8
        assert payload["options"]["top_k"] == 20
        assert "num_ctx" not in payload["options"]
        assert payload["keep_alive"] == "10m"
        return httpx.Response(
            200,
            json={
                "model": "qwen3:4b-instruct",
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
                "prompt_eval_count": 1,
                "eval_count": 1,
                "load_duration": 2_000_000,
                "prompt_eval_duration": 3_000_000,
                "eval_duration": 4_000_000,
                "total_duration": 9_000_000,
            },
        )

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    response = await provider.chat(
        ProviderChatRequest(
            model="qwen3:4b-instruct",
            messages=[ChatMessage(role="user", content="hi")],
            keep_alive="10m",
        )
    )
    assert response.content == "ok"
    assert response.prompt_eval_count == 1
    assert response.eval_count == 1
    assert response.load_duration_ms == 2
    assert response.prompt_eval_duration_ms == 3
    assert response.eval_duration_ms == 4
    assert response.total_duration_ms == 9
    await provider.close()


@pytest.mark.asyncio
async def test_ollama_request_includes_num_ctx_when_configured():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["options"]["num_ctx"] == 4096
        return httpx.Response(
            200,
            json={
                "model": "qwen3:4b-instruct",
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
                "prompt_eval_count": 1,
                "eval_count": 1,
            },
        )

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    response = await provider.chat(
        ProviderChatRequest(
            model="qwen3:4b-instruct",
            messages=[ChatMessage(role="user", content="hi")],
            num_ctx=4096,
        )
    )
    assert response.content == "ok"
    await provider.close()


@pytest.mark.asyncio
async def test_ollama_streaming_yields_deltas_and_final_response():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["think"] is False
        lines = [
            json.dumps(
                {
                    "model": "qwen3:4b-instruct",
                    "message": {"role": "assistant", "content": "hel"},
                    "done": False,
                }
            ),
            json.dumps(
                {
                    "model": "qwen3:4b-instruct",
                    "message": {"role": "assistant", "content": "lo"},
                    "done": False,
                }
            ),
            json.dumps(
                {
                    "model": "qwen3:4b-instruct",
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 2,
                    "eval_count": 3,
                    "eval_duration": 4_000_000,
                }
            ),
        ]
        return httpx.Response(200, content=("\n".join(lines) + "\n").encode())

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    events = [
        event
        async for event in provider.chat_stream(
            ProviderChatRequest(
                model="qwen3:4b-instruct",
                messages=[ChatMessage(role="user", content="hi")],
            )
        )
    ]

    assert [event.type for event in events] == [
        "response.started",
        "response.delta",
        "response.delta",
        "response.completed",
    ]
    assert "".join(event.delta or "" for event in events) == "hello"
    assert events[-1].response is not None
    assert events[-1].response.content == "hello"
    assert events[-1].response.usage.total_tokens == 5
    assert events[-1].response.generation_ms == 4
    await provider.close()


@pytest.mark.asyncio
async def test_qwen3_instruct_preserves_user_system_message_without_directive():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["think"] is False
        assert payload["options"]["temperature"] == 0.2
        assert payload["options"]["top_p"] == 0.8
        assert payload["options"]["top_k"] == 20
        assert payload["messages"] == [
            {"role": "system", "content": "Use terse explanations."},
            {"role": "user", "content": "hi"},
        ]
        return httpx.Response(
            200,
            json={
                "model": "qwen3:4b-instruct",
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
            },
        )

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    await provider.chat(
        ProviderChatRequest(
            model="qwen3:4b-instruct",
            messages=[
                ChatMessage(role="system", content="Use terse explanations."),
                ChatMessage(role="user", content="hi"),
            ],
            temperature=0.2,
        )
    )
    await provider.close()


@pytest.mark.asyncio
async def test_hybrid_qwen3_non_thinking_request_keeps_defensive_directive():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["think"] is False
        assert payload["stream"] is False
        assert payload["messages"][0]["role"] == "system"
        assert "/no_think" in payload["messages"][0]["content"]
        assert payload["messages"][1] == {
            "role": "system",
            "content": "Use terse explanations.",
        }
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
            },
        )

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    await provider.chat(
        ProviderChatRequest(
            model="qwen3:8b",
            messages=[
                ChatMessage(role="system", content="Use terse explanations."),
                ChatMessage(role="user", content="hi"),
            ],
            temperature=0.2,
        )
    )
    await provider.close()


@pytest.mark.asyncio
async def test_hybrid_qwen3_thinking_request_skips_defensive_directive():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["think"] is True
        assert payload["messages"] == [{"role": "user", "content": "hi"}]
        return httpx.Response(
            200,
            json={
                "model": "qwen3:8b",
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
            },
        )

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    await provider.chat(
        ProviderChatRequest(
            model="qwen3:8b",
            messages=[ChatMessage(role="user", content="hi")],
            temperature=0.2,
            think=True,
        )
    )
    await provider.close()


@pytest.mark.asyncio
async def test_provider_does_not_add_qwen_directive_to_non_qwen_model():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["think"] is False
        assert payload["messages"][0] == {"role": "user", "content": "hi"}
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "message": {"role": "assistant", "content": "ok"},
                "done": True,
            },
        )

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    await provider.chat(
        ProviderChatRequest(
            model="llama3.2:3b",
            messages=[ChatMessage(role="user", content="hi")],
            temperature=0.2,
        )
    )
    await provider.close()


def test_normalizes_ollama_embed_response_batch():
    response = normalize_embed_response(
        {"model": "qwen3-embedding:0.6b", "embeddings": [[1, 2.0], [3, 4]]},
        "qwen3-embedding:0.6b",
        2,
        7,
    )
    assert response.model == "qwen3-embedding:0.6b"
    assert response.dimension == 2
    assert response.embeddings == [[1.0, 2.0], [3.0, 4.0]]


@pytest.mark.asyncio
async def test_ollama_embed_request_includes_keep_alive():
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["keep_alive"] == "10m"
        return httpx.Response(
            200,
            json={
                "model": "qwen3-embedding:0.6b",
                "embeddings": [[1.0, 2.0]],
            },
        )

    provider = OllamaProvider("http://127.0.0.1:11434", 1)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    response = await provider.embed(
        ProviderEmbeddingRequest(
            model="qwen3-embedding:0.6b",
            texts=["query"],
            keep_alive="10m",
        )
    )
    assert response.dimension == 2
    await provider.close()


def test_rejects_inconsistent_embedding_dimensions():
    with pytest.raises(ProviderMalformedResponse):
        normalize_embed_response(
            {"embeddings": [[1, 2], [3]]},
            "qwen3-embedding:0.6b",
            2,
            7,
        )
