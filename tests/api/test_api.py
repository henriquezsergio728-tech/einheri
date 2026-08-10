from __future__ import annotations

import httpx
import pytest

from tests.fixtures.fakes import FakeProvider
from valhalla_ai.main import create_test_app


def transport(settings, provider=None) -> httpx.ASGITransport:
    return httpx.ASGITransport(app=create_test_app(settings, provider or FakeProvider()))


@pytest.mark.asyncio
async def test_health_does_not_require_ollama(settings):
    async with httpx.AsyncClient(
        transport=transport(settings, FakeProvider(reachable=False)),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_ready_success(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


@pytest.mark.asyncio
async def test_ready_failure_when_model_missing(settings):
    async with httpx.AsyncClient(
        transport=transport(settings, FakeProvider(models=["qwen3:4b-instruct"])),
        base_url="http://test",
    ) as client:
        response = await client.get("/ready")
    assert response.status_code == 503
    models = response.json()["ollama"]["models"]
    assert models["qwen3:4b-instruct"] is True
    assert models["qwen3:8b"] is False


@pytest.mark.asyncio
async def test_models(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["models"][0]["alias"] == "local-fast"
    assert body["models"][0]["model"] == "qwen3:4b-instruct"


@pytest.mark.asyncio
async def test_tools_list_exposes_safe_specs(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.get("/v1/tools")

    assert response.status_code == 200
    body = response.json()
    names = [tool["name"] for tool in body]
    assert names == [
        "git.diff",
        "git.log",
        "git.status",
        "knowledge.search",
        "system.capabilities",
        "workspace.files",
        "workspace.info",
        "workspace.read",
    ]
    assert all("handler" not in tool for tool in body)
    assert {tool["risk"] for tool in body} == {"READ_ONLY"}


@pytest.mark.asyncio
async def test_route(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.post(
            "/v1/route",
            json={"prompt": "Review this event sourcing architecture", "task_type": "architecture"},
        )
    assert response.status_code == 200
    assert response.json()["selected_alias"] == "local-general"


@pytest.mark.asyncio
async def test_chat_with_mocked_provider(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat",
            headers={"x-request-id": "req-1"},
            json={"messages": [{"role": "user", "content": "Explain CAP"}]},
        )
    assert response.status_code == 200
    assert response.json()["request_id"] == "req-1"
    assert response.json()["usage"]["total_tokens"] == 7


@pytest.mark.asyncio
async def test_invalid_role_error_has_request_id(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat",
            headers={"x-request-id": "bad-role"},
            json={"messages": [{"role": "tool", "content": "no"}]},
        )
    assert response.status_code == 400
    assert response.json()["error"]["request_id"] == "bad-role"


@pytest.mark.asyncio
async def test_empty_messages(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.post("/v1/chat", json={"messages": []})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


@pytest.mark.asyncio
async def test_unknown_forced_model(settings):
    async with httpx.AsyncClient(transport=transport(settings), base_url="http://test") as client:
        response = await client.post(
            "/v1/route",
            json={"prompt": "hi", "force_model": "remote"},
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_REQUEST"


@pytest.mark.asyncio
async def test_ollama_unavailable(settings):
    async with httpx.AsyncClient(
        transport=transport(settings, FakeProvider(reachable=False)),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "OLLAMA_UNAVAILABLE"


@pytest.mark.asyncio
async def test_model_unavailable(settings):
    async with httpx.AsyncClient(
        transport=transport(settings, FakeProvider(models=["qwen3:4b-instruct"])),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat",
            json={
                "messages": [{"role": "user", "content": "Review this distributed architecture"}],
                "task_type": "architecture",
            },
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_UNAVAILABLE"


@pytest.mark.asyncio
async def test_timeout_response(settings):
    async with httpx.AsyncClient(
        transport=transport(settings, FakeProvider(timeout=True)),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "INFERENCE_TIMEOUT"


@pytest.mark.asyncio
async def test_empty_truncated_model_response(settings):
    async with httpx.AsyncClient(
        transport=transport(settings, FakeProvider(empty=True)),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat",
            headers={"x-request-id": "empty-output"},
            json={
                "messages": [{"role": "user", "content": "Explain CAP theorem"}],
                "max_tokens": 400,
            },
        )
    body = response.json()
    assert response.status_code == 502
    assert body["error"]["code"] == "OUTPUT_TRUNCATED"
    assert body["error"]["request_id"] == "empty-output"
    assert body["error"]["details"]["finish_reason"] == "length"
    assert body["error"]["details"]["thinking_chars"] == 12


@pytest.mark.asyncio
async def test_reasoning_output_leak_response(settings):
    async with httpx.AsyncClient(
        transport=transport(settings, FakeProvider(reasoning_leak=True)),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat",
            headers={"x-request-id": "reasoning-leak"},
            json={
                "messages": [{"role": "user", "content": "Explain CAP theorem"}],
                "max_tokens": 400,
            },
        )
    body = response.json()
    assert response.status_code == 502
    assert body["error"]["code"] == "REASONING_OUTPUT_LEAK"
    assert body["error"]["request_id"] == "reasoning-leak"
    assert body["error"]["details"] == {
        "model": "qwen3:4b-instruct",
        "finish_reason": "length",
    }
