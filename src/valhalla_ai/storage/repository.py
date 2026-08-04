from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from valhalla_ai.storage.database import connect, initialize
from valhalla_ai.telemetry.models import TelemetryRecord


class TelemetryRepository:
    def __init__(self, database_path: Path, log_content: bool = False) -> None:
        self.database_path = database_path
        self.log_content = log_content
        initialize(database_path)

    def record(self, telemetry: TelemetryRecord) -> None:
        prompt_content = telemetry.prompt_content if self.log_content else None
        response_content = telemetry.response_content if self.log_content else None
        metadata_json = json.dumps(telemetry.metadata or {}, separators=(",", ":"), sort_keys=True)
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO inference_requests (
                  request_id, created_at, profile, task_type, selected_alias, provider, model,
                  complexity_score, route_reason, forced_model, status, prompt_chars, message_count,
                  prompt_tokens, completion_tokens, total_tokens,
                  provider_latency_ms, total_latency_ms,
                  error_code, error_message, metadata_json, prompt_content, response_content
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    telemetry.request_id,
                    telemetry.created_at,
                    telemetry.profile,
                    telemetry.task_type,
                    telemetry.selected_alias,
                    telemetry.provider,
                    telemetry.model,
                    telemetry.complexity_score,
                    telemetry.route_reason,
                    telemetry.forced_model,
                    telemetry.status,
                    telemetry.prompt_chars,
                    telemetry.message_count,
                    telemetry.prompt_tokens,
                    telemetry.completion_tokens,
                    telemetry.total_tokens,
                    telemetry.provider_latency_ms,
                    telemetry.total_latency_ms,
                    telemetry.error_code,
                    telemetry.error_message,
                    metadata_json,
                    prompt_content,
                    response_content,
                ),
            )

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT request_id, created_at, profile, task_type, selected_alias, provider, model,
                       complexity_score, route_reason, forced_model, status, prompt_chars,
                       message_count, prompt_tokens, completion_tokens, total_tokens,
                       provider_latency_ms, total_latency_ms, error_code, error_message,
                       metadata_json
                FROM inference_requests
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    metadata = item.pop("metadata_json", None)
    item["metadata"] = json.loads(metadata) if metadata else {}
    return item
