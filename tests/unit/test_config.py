from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from valhalla_ai.config import OfflinePolicyViolation, Settings, load_settings


def test_environment_overrides(tmp_path):
    config = tmp_path / "offline.yaml"
    config.write_text("profile: offline\n", encoding="utf-8")
    settings = load_settings(
        config,
        {
            "VALHALLA_AI_OLLAMA_URL": "http://localhost:11434",
            "VALHALLA_AI_LIGHT_MODEL": "qwen3:4b-test",
            "VALHALLA_AI_GENERAL_MODEL": "qwen3:8b-test",
            "VALHALLA_AI_EMBED_MODEL": "qwen3-embedding:test",
            "VALHALLA_AI_DATABASE_PATH": str(tmp_path / "custom.db"),
            "VALHALLA_AI_REQUEST_TIMEOUT": "12",
            "VALHALLA_AI_LOCAL_FAST_GROUNDED_NUM_CTX": "8192",
            "VALHALLA_AI_CLOUD_FAST_INPUT_USD_PER_1M_CEILING": "1.50",
            "VALHALLA_AI_CLOUD_FAST_OUTPUT_USD_PER_1M_CEILING": "3.25",
            "VALHALLA_AI_CLOUD_FAST_MAX_OUTPUT_TOKENS": "256",
            "VALHALLA_AI_CLOUD_COST_SAFETY_MULTIPLIER": "1.10",
            "VALHALLA_AI_TRUST_LITELLM_REPORTED_COST": "true",
            "VALHALLA_AI_KNOWLEDGE_CHUNK_CHARS": "900",
            "VALHALLA_AI_KNOWLEDGE_CHUNK_OVERLAP": "90",
            "VALHALLA_AI_KNOWLEDGE_MAX_CHUNKS_PER_SOURCE": "2",
        },
    )
    assert settings.models.lightweight == "qwen3:4b-test"
    assert settings.models.embedding == "qwen3-embedding:test"
    assert settings.ollama.timeout_seconds == 12
    assert settings.ollama.local_fast_grounded_num_ctx == 8192
    assert settings.storage.database_path == tmp_path / "custom.db"
    ceiling = settings.cloud.pricing_ceiling["cloud-fast"]
    assert ceiling.input_usd_per_million_tokens == Decimal("1.50")
    assert ceiling.output_usd_per_million_tokens == Decimal("3.25")
    assert ceiling.max_output_tokens == 256
    assert ceiling.safety_multiplier == Decimal("1.10")
    assert settings.cloud.trust_litellm_reported_cost is True
    assert settings.knowledge.target_chunk_chars == 900
    assert settings.knowledge.chunk_overlap_chars == 90
    assert settings.knowledge.chat_max_chunks_per_source == 2


def test_default_lightweight_model_is_instruct():
    settings = Settings()
    assert settings.models.lightweight == "qwen3:4b-instruct"
    assert settings.model_aliases["local-fast"] == "qwen3:4b-instruct"
    assert settings.model_aliases["local-general"] == "qwen3:8b"


def test_offline_policy_rejects_remote_ollama_url():
    settings = Settings(ollama={"base_url": "https://example.com"})
    with pytest.raises(OfflinePolicyViolation):
        settings.enforce_offline_policy()


def test_rejects_unknown_profile():
    with pytest.raises(ValidationError):
        Settings(profile="unknown")


def test_hybrid_profile_loading(tmp_path):
    settings = Settings(
        profile="hybrid",
        cloud={
            "enabled": True,
            "gateway_url": "http://127.0.0.1:4000",
            "gateway_key": "internal",
            "pricing_ceiling": {
                "cloud-fast": {
                    "input_usd_per_million_tokens": "1",
                    "output_usd_per_million_tokens": "1",
                },
                "cloud-expert": {
                    "input_usd_per_million_tokens": "1",
                    "output_usd_per_million_tokens": "1",
                },
            },
        },
        storage={"database_path": tmp_path / "ai.db"},
    )
    assert settings.cloud.enabled is True
    assert settings.cloud.trust_litellm_reported_cost is False
    assert settings.model_aliases["cloud-fast"] == "cloud-fast"
    assert settings.budgets.mode == "hard"


def test_hybrid_requires_gateway_configuration():
    with pytest.raises(ValidationError):
        Settings(profile="hybrid", cloud={"enabled": True})


def test_offline_profile_does_not_require_cloud_credentials():
    settings = Settings(profile="offline")
    assert settings.cloud.enabled is False
