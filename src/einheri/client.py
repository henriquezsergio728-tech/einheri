from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx


class EinheriError(RuntimeError):
    pass


class EinheriConnectionError(EinheriError):
    pass


class EinheriAPIError(EinheriError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.request_id = request_id


class EinheriClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8090", timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> EinheriClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def ready(self) -> dict[str, Any]:
        return self._get("/ready", allow_error_status=True)

    def models(self) -> dict[str, Any]:
        return self._get("/v1/models")

    def chat(
        self,
        message: str | list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": _messages(message),
        }
        if model is not None:
            payload["force_model"] = model
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        return self._post("/v1/chat", payload)

    def chat_stream(
        self,
        message: str | list[dict[str, str]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        payload: dict[str, Any] = {
            "messages": _messages(message),
        }
        if model is not None:
            payload["force_model"] = model
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        try:
            with self._client.stream("POST", "/v1/chat/stream", json=payload) as response:
                self._raise_for_status(response)
                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    yield json.loads(line[6:])
        except httpx.RequestError as exc:
            raise EinheriConnectionError(str(exc)) from exc

    def _get(self, path: str, *, allow_error_status: bool = False) -> dict[str, Any]:
        try:
            response = self._client.get(path)
        except httpx.RequestError as exc:
            raise EinheriConnectionError(str(exc)) from exc
        if not allow_error_status:
            self._raise_for_status(response)
        return response.json()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.post(path, json=payload)
        except httpx.RequestError as exc:
            raise EinheriConnectionError(str(exc)) from exc
        self._raise_for_status(response)
        return response.json()

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        code = None
        message = response.text
        request_id = response.headers.get("x-request-id")
        try:
            body = response.json()
        except ValueError:
            body = {}
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            code = error.get("code")
            message = error.get("message") or message
            request_id = error.get("request_id") or request_id
        raise EinheriAPIError(
            message,
            status_code=response.status_code,
            code=code,
            request_id=request_id,
        )


def _messages(message: str | list[dict[str, str]]) -> list[dict[str, str]]:
    if isinstance(message, str):
        return [{"role": "user", "content": message}]
    return message
