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


class ToolApprovalRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def create(self, record: dict[str, Any]) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO tool_approvals (
                  approval_id, request_id, tool_call_id, workspace_id, tool_name, risk,
                  invocation_hash, preview_hash, precondition_hash, state, created_at,
                  expires_at, decided_at, consumed_at, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["approval_id"],
                    record["request_id"],
                    record["tool_call_id"],
                    record.get("workspace_id"),
                    record["tool_name"],
                    record["risk"],
                    record["invocation_hash"],
                    record["preview_hash"],
                    record["precondition_hash"],
                    record["state"],
                    record["created_at"],
                    record["expires_at"],
                    record.get("decided_at"),
                    record.get("consumed_at"),
                    _json(record.get("metadata", {})),
                ),
            )

    def get(self, approval_id: str) -> dict[str, Any] | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT approval_id, request_id, tool_call_id, workspace_id, tool_name, risk,
                       invocation_hash, preview_hash, precondition_hash, state, created_at,
                       expires_at, decided_at, consumed_at, metadata_json
                FROM tool_approvals
                WHERE approval_id = ?
                """,
                (approval_id,),
            ).fetchone()
        return dict(row) if row else None

    def set_state(self, approval_id: str, state: str, *, field: str | None = None) -> None:
        column = {"decided_at", "consumed_at"}.intersection({field or ""})
        timestamp_column = next(iter(column), None)
        assignment = "state = ?"
        values: list[Any] = [state]
        if timestamp_column:
            assignment += f", {timestamp_column} = datetime('now')"
        values.append(approval_id)
        with connect(self.database_path) as connection:
            connection.execute(
                f"UPDATE tool_approvals SET {assignment} WHERE approval_id = ?",
                values,
            )

    def transition_state(
        self,
        approval_id: str,
        *,
        from_states: set[str],
        to_state: str,
        field: str | None = None,
    ) -> bool:
        if not from_states:
            return False
        column = {"decided_at", "consumed_at"}.intersection({field or ""})
        timestamp_column = next(iter(column), None)
        assignment = "state = ?"
        values: list[Any] = [to_state]
        if timestamp_column:
            assignment += f", {timestamp_column} = datetime('now')"
        placeholders = ",".join("?" for _ in from_states)
        values.extend(sorted(from_states))
        values.append(approval_id)
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                f"""
                UPDATE tool_approvals
                SET {assignment}
                WHERE state IN ({placeholders}) AND approval_id = ?
                """,
                values,
            )
        return cursor.rowcount == 1

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT approval_id, request_id, tool_call_id, workspace_id, tool_name, risk,
                       invocation_hash, preview_hash, precondition_hash, state, created_at,
                       expires_at, decided_at, consumed_at, metadata_json
                FROM tool_approvals
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))
