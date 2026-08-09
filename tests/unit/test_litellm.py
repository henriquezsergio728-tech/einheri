from __future__ import annotations

from decimal import Decimal

import httpx
import pytest

from valhalla_ai.providers.base import CloudAuthFailed, ProviderMalformedResponse
from valhalla_ai.providers.litellm import _cloud_error_from_status, normalize_chat_response


def _body(**updates):
    body = {
        "id": "chatcmpl-test",
        "model": "cloud-fast",
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }
    body.update(updates)
    return body


def test_litellm_authentication_mapping():
    assert isinstance(_cloud_error_from_status(401), CloudAuthFailed)
    assert isinstance(_cloud_error_from_status(403), CloudAuthFailed)


def test_litellm_cost_extraction_from_body():
    response = normalize_chat_response(
        _body(response_cost="0.000123"),
        "cloud-fast",
        4,
    )
    assert response.provider_reported_cost_usd == Decimal("0.000123")
    assert response.actual_cost_usd is None


def test_litellm_cost_extraction_from_hidden_params():
    response = normalize_chat_response(
        _body(_hidden_params={"response_cost": 0.000456}),
        "cloud-fast",
        4,
    )
    assert response.provider_reported_cost_usd == Decimal("0.000456")


def test_litellm_cost_extraction_from_header():
    response = normalize_chat_response(
        _body(),
        "cloud-fast",
        4,
        httpx.Headers({"x-litellm-response-cost": "0.000789"}),
    )
    assert response.provider_reported_cost_usd == Decimal("0.000789")


def test_litellm_cost_absent_remains_null():
    response = normalize_chat_response(_body(), "cloud-fast", 4)
    assert response.provider_reported_cost_usd is None
    assert response.actual_cost_usd is None


@pytest.mark.parametrize("value", ["not-money", "-0.1"])
def test_litellm_malformed_or_negative_cost_rejected(value):
    with pytest.raises(ProviderMalformedResponse):
        normalize_chat_response(_body(response_cost=value), "cloud-fast", 4)
