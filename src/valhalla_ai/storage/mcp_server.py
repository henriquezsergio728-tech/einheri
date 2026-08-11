from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from valhalla_ai.storage.database import connect, initialize


@dataclass(frozen=True)
class McpServerExportRecord:
    tool_name: str
    enabled: bool
    created_at: str
    updated_at: str


class McpServerExportRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def list(self) -> list[McpServerExportRecord]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT tool_name, enabled, created_at, updated_at
                FROM mcp_server_exports
                ORDER BY tool_name ASC
                """
            ).fetchall()
        return [_record(row) for row in rows]

    def enabled_tool_names(self) -> list[str]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT tool_name
                FROM mcp_server_exports
                WHERE enabled = 1
                ORDER BY tool_name ASC
                """
            ).fetchall()
        return [row["tool_name"] for row in rows]

    def set_enabled(self, tool_name: str, enabled: bool) -> McpServerExportRecord:
        now = datetime.now(UTC).isoformat()
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO mcp_server_exports (tool_name, enabled, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(tool_name) DO UPDATE SET
                  enabled = excluded.enabled,
                  updated_at = excluded.updated_at
                """,
                (tool_name, int(enabled), now, now),
            )
        return self.require(tool_name)

    def require(self, tool_name: str) -> McpServerExportRecord:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT tool_name, enabled, created_at, updated_at
                FROM mcp_server_exports
                WHERE tool_name = ?
                """,
                (tool_name,),
            ).fetchone()
        if row is None:
            raise KeyError(tool_name)
        return _record(row)


def _record(row) -> McpServerExportRecord:
    return McpServerExportRecord(
        tool_name=row["tool_name"],
        enabled=bool(row["enabled"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )
