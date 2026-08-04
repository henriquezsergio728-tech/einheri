from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, HttpUrl, ValidationError, field_validator

SERVICE_NAME = "valhalla-ai"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config" / "offline.yaml"


class NetworkConfig(BaseModel):
    allow_remote_providers: bool = False
    allow_web_access: bool = False


class OllamaConfig(BaseModel):
    base_url: HttpUrl = Field(default="http://127.0.0.1:11434")
    timeout_seconds: float = Field(default=180, gt=0, le=600)


class ModelConfig(BaseModel):
    lightweight: str = "qwen3:4b-instruct"
    general: str = "qwen3:8b"

    @field_validator("lightweight", "general")
    @classmethod
    def local_model_name(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("model name cannot be empty")
        if "://" in clean or "/" in clean.split(":")[0]:
            raise ValueError("remote model identifiers are not allowed in offline profile")
        return clean


class RoutingConfig(BaseModel):
    default_model: str = "lightweight"
    complexity_threshold: int = Field(default=4, ge=0, le=10)
    allow_model_fallback: bool = False

    @field_validator("default_model")
    @classmethod
    def known_default(cls, value: str) -> str:
        if value not in {"lightweight", "general"}:
            raise ValueError("default_model must be lightweight or general")
        return value


class StorageConfig(BaseModel):
    database_path: Path = Path("./data/valhalla-ai.db")
    log_content: bool = False


class LimitsConfig(BaseModel):
    max_body_bytes: int = Field(default=262144, gt=0)
    max_messages: int = Field(default=32, ge=1, le=128)
    max_message_chars: int = Field(default=24000, ge=1)
    max_prompt_chars: int = Field(default=64000, ge=1)
    max_tokens_limit: int = Field(default=8192, ge=1)


class Settings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8090, ge=1, le=65535)
    profile: str = "offline"
    log_level: str = "INFO"
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    models: ModelConfig = Field(default_factory=ModelConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)

    @field_validator("profile")
    @classmethod
    def offline_only(cls, value: str) -> str:
        if value != "offline":
            raise ValueError("Phase 1 only supports the offline profile")
        return value

    @field_validator("host")
    @classmethod
    def localhost_default_boundary(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("host cannot be empty")
        return value.strip()

    def enforce_offline_policy(self) -> None:
        if self.profile != "offline":
            raise OfflinePolicyViolation("Only the offline profile is supported")
        if self.network.allow_remote_providers or self.network.allow_web_access:
            raise OfflinePolicyViolation("Remote providers and web access are disabled in Phase 1")
        allowed_hosts = {
            "127.0.0.1",
            "localhost",
            "::1",
            "host.docker.internal",
            "host.containers.internal",
        }
        if self.ollama.base_url.host not in allowed_hosts:
            raise OfflinePolicyViolation(
                "Ollama base URL must point to localhost in offline profile"
            )

    @property
    def model_aliases(self) -> dict[str, str]:
        return {
            "local-fast": self.models.lightweight,
            "local-general": self.models.general,
        }


class OfflinePolicyViolation(RuntimeError):
    pass


def _parse_scalar(value: str) -> Any:
    clean = value.strip().strip("\"'")
    if clean.lower() == "true":
        return True
    if clean.lower() == "false":
        return False
    try:
        return int(clean)
    except ValueError:
        pass
    try:
        return float(clean)
    except ValueError:
        return clean


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current_section: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith(" ") and line.endswith(":"):
            current_section = line[:-1].strip()
            data[current_section] = {}
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if line.startswith(" ") and current_section:
            data[current_section][key.strip()] = _parse_scalar(value)
        else:
            current_section = None
            data[key.strip()] = _parse_scalar(value)
    return data


def _merge_env(config: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    merged = dict(config)
    if value := env.get("VALHALLA_AI_HOST"):
        merged["host"] = value
    if value := env.get("VALHALLA_AI_PORT"):
        merged["port"] = int(value)
    if value := env.get("VALHALLA_AI_PROFILE"):
        merged["profile"] = value
    if value := env.get("VALHALLA_AI_LOG_LEVEL"):
        merged["log_level"] = value
    if value := env.get("VALHALLA_AI_OLLAMA_URL"):
        merged.setdefault("ollama", {})["base_url"] = value
    if value := env.get("VALHALLA_AI_REQUEST_TIMEOUT"):
        merged.setdefault("ollama", {})["timeout_seconds"] = float(value)
    if value := env.get("VALHALLA_AI_LIGHT_MODEL"):
        merged.setdefault("models", {})["lightweight"] = value
    if value := env.get("VALHALLA_AI_GENERAL_MODEL"):
        merged.setdefault("models", {})["general"] = value
    if value := env.get("VALHALLA_AI_DATABASE_PATH"):
        merged.setdefault("storage", {})["database_path"] = value
    return merged


def load_settings(config_path: Path | None = None, env: dict[str, str] | None = None) -> Settings:
    path = config_path or Path(os.environ.get("VALHALLA_AI_CONFIG", DEFAULT_CONFIG_PATH))
    raw = _load_simple_yaml(path) if path.exists() else {}
    settings = Settings.model_validate(_merge_env(raw, env or os.environ))
    settings.enforce_offline_policy()
    return settings


@lru_cache
def get_settings() -> Settings:
    try:
        return load_settings()
    except (ValidationError, OfflinePolicyViolation) as exc:
        raise RuntimeError(f"Invalid Valhalla AI configuration: {exc}") from exc
