from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TelemetryRecord:
    request_id: str
    created_at: str
    profile: str
    task_type: str | None
    selected_alias: str
    provider: str
    model: str
    complexity_score: int
    route_reason: str
    forced_model: str | None
    status: str
    prompt_chars: int
    message_count: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    provider_latency_ms: int | None = None
    total_latency_ms: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] | None = None
    prompt_content: str | None = None
    response_content: str | None = None
