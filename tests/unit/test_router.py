from __future__ import annotations

import pytest

from valhalla_ai.orchestration.router import DeterministicRouter, UnknownModelAlias


def test_routes_short_definition_to_4b(settings):
    decision = DeterministicRouter(settings).route(prompt="What is eventual consistency?")
    assert decision.selected_alias == "local-fast"
    assert decision.selected_model == "qwen3:4b-instruct"


def test_routes_architecture_to_8b(settings):
    decision = DeterministicRouter(settings).route(
        prompt="Review this distributed transaction architecture and compare tradeoffs.",
        task_type="architecture",
    )
    assert decision.selected_alias == "local-general"
    assert decision.selected_model == "qwen3:8b"
    assert decision.complexity_score >= settings.routing.complexity_threshold


def test_routes_code_review_to_8b(settings):
    decision = DeterministicRouter(settings).route(
        prompt="Code review this function:\n```python\ndef x():\n    return 1\n```",
        task_type="code_review",
    )
    assert decision.selected_alias == "local-general"


def test_score_clamping(settings):
    prompt = "security architecture distributed debug compare " * 2000
    decision = DeterministicRouter(settings).route(prompt=prompt, task_type="security")
    assert decision.complexity_score == 10


def test_force_model(settings):
    decision = DeterministicRouter(settings).route(prompt="Define CAP", force_model="local-general")
    assert decision.selected_alias == "local-general"
    assert decision.forced is True


def test_rejects_unknown_force_model(settings):
    with pytest.raises(UnknownModelAlias):
        DeterministicRouter(settings).route(prompt="Hello", force_model="openai-gpt")
