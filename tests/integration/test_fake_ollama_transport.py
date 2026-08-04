from __future__ import annotations

import httpx
import pytest

from valhalla_ai.api.schemas import ChatMessage
from valhalla_ai.providers.base import ProviderChatRequest
from valhalla_ai.providers.ollama import OllamaProvider


@pytest.mark.asyncio
async def test_provider_lists_and_chats_against_fake_ollama_server():
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen3:4b-instruct"}, {"name": "qwen3:8b"}]}
            )
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:8b",
                    "message": {"role": "assistant", "content": '{"label":"ok"}'},
                    "done": True,
                    "done_reason": "stop",
                },
            )
        return httpx.Response(404)

    provider = OllamaProvider("http://127.0.0.1:11434", 2)
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://x"
    )  # noqa: SLF001
    models = await provider.list_models()
    response = await provider.chat(
        ProviderChatRequest(
            model="qwen3:8b",
            messages=[ChatMessage(role="user", content="classify")],
            temperature=0.2,
        )
    )
    assert [model.name for model in models] == ["qwen3:4b-instruct", "qwen3:8b"]
    assert response.content == '{"label":"ok"}'
    await provider.close()
