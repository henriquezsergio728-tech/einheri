from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from valhalla_ai.storage.database import connect, initialize


class ToolExecutionRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def record(self, record: dict[str, Any]) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO tool_executions (
                  tool_execution_id, request_id, tool_call_id, tool_name, workspace_id, risk,
                  status, started_at, finished_at, duration_ms, approval_required,
                  approval_state, error_code, input_metadata_json, result_metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["tool_execution_id"],
                    record["request_id"],
                    record["tool_call_id"],
                    record["tool_name"],
                    record.get("workspace_id"),
                    record["risk"],
                    record["status"],
                    record["started_at"],
                    record.get("finished_at"),
                    record.get("duration_ms"),
                    1 if record.get("approval_required") else 0,
                    record.get("approval_state", "not_required"),
                    record.get("error_code"),
                    _json(record.get("input_metadata", {})),
                    _json(record.get("result_metadata", {})),
                ),
            )

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT tool_execution_id, request_id, tool_call_id, tool_name, workspace_id,
                       risk, status, started_at, finished_at, duration_ms, approval_required,
                       approval_state, error_code, input_metadata_json, result_metadata_json
                FROM tool_executions
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
