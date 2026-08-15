from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from einheri.config import OfflinePolicyViolation, Settings, load_settings
from einheri.paths import default_paths


def test_environment_overrides(tmp_path):
    config = tmp_path / "offline.yaml"
    config.write_text("profile: offline\n", encoding="utf-8")
    settings = load_settings(
        config,
        {
            "EINHERI_OLLAMA_URL": "http://localhost:11434",
            "EINHERI_LIGHT_MODEL": "qwen3:4b-test",
            "EINHERI_GENERAL_MODEL": "qwen3:8b-test",
            "EINHERI_EMBED_MODEL": "qwen3-embedding:test",
            "EINHERI_DATABASE_PATH": str(tmp_path / "custom.db"),
            "EINHERI_REQUEST_TIMEOUT": "12",
            "EINHERI_LOCAL_FAST_GROUNDED_NUM_CTX": "8192",
            "EINHERI_CLOUD_FAST_INPUT_USD_PER_1M_CEILING": "1.50",
            "EINHERI_CLOUD_FAST_OUTPUT_USD_PER_1M_CEILING": "3.25",
            "EINHERI_CLOUD_FAST_MAX_OUTPUT_TOKENS": "256",
            "EINHERI_CLOUD_COST_SAFETY_MULTIPLIER": "1.10",
            "EINHERI_TRUST_LITELLM_REPORTED_COST": "true",
            "EINHERI_KNOWLEDGE_CHUNK_CHARS": "900",
            "EINHERI_KNOWLEDGE_CHUNK_OVERLAP": "90",
            "EINHERI_KNOWLEDGE_MAX_CHUNKS_PER_SOURCE": "2",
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


def test_xdg_roots_drive_default_paths(tmp_path):
    env = {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }

    paths = default_paths(env)
    settings = load_settings(env=env)

    assert paths.config_dir == tmp_path / "config" / "einheri"
    assert paths.config_file == tmp_path / "config" / "einheri" / "config.yaml"
    assert paths.data_dir == tmp_path / "data" / "einheri"
    assert paths.database_file == tmp_path / "data" / "einheri" / "einheri.db"
    assert paths.cache_dir == tmp_path / "cache" / "einheri"
    assert settings.storage.database_path == paths.database_file


def test_xdg_roots_fall_back_under_home(tmp_path):
    env = {"HOME": str(tmp_path / "home")}

    paths = default_paths(env)
    settings = load_settings(env=env)

    assert paths.config_dir == tmp_path / "home" / ".config" / "einheri"
    assert paths.data_dir == tmp_path / "home" / ".local" / "share" / "einheri"
    assert paths.cache_dir == tmp_path / "home" / ".cache" / "einheri"
    assert settings.storage.database_path == paths.database_file


def test_config_and_database_overrides_take_precedence(tmp_path):
    config = tmp_path / "explicit.yaml"
    configured_db = tmp_path / "configured.db"
    env_db = tmp_path / "env.db"
    config.write_text(
        f"profile: offline\nstorage:\n  database_path: {configured_db}\n",
        encoding="utf-8",
    )
    env = {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "ignored-config-root"),
        "XDG_DATA_HOME": str(tmp_path / "ignored-data-root"),
        "EINHERI_CONFIG": str(config),
    }

    configured = load_settings(env=env)
    overridden = load_settings(env={**env, "EINHERI_DATABASE_PATH": str(env_db)})

    assert configured.storage.database_path == configured_db
    assert overridden.storage.database_path == env_db


def test_no_legacy_environment_fallback(tmp_path):
    legacy_prefix = "VAL" + "HALLA"
    legacy_db = tmp_path / "legacy.db"
    env = {
        "HOME": str(tmp_path / "home"),
        f"{legacy_prefix}_HOME": str(tmp_path / "legacy-host"),
        f"{legacy_prefix}_AI_DATABASE_PATH": str(legacy_db),
    }

    settings = load_settings(env=env)

    assert settings.storage.database_path == default_paths(env).database_file
    assert settings.storage.database_path != legacy_db


def test_fresh_empty_state_defaults_are_valid(tmp_path):
    env = {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "fresh-config"),
        "XDG_DATA_HOME": str(tmp_path / "fresh-data"),
        "XDG_CACHE_HOME": str(tmp_path / "fresh-cache"),
    }

    settings = load_settings(env=env)

    assert settings.profile == "offline"
    assert settings.storage.database_path == tmp_path / "fresh-data" / "einheri" / "einheri.db"
    assert not settings.storage.database_path.exists()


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
