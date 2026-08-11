from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from valhalla_ai.storage.database import connect, initialize


class McpConfigurationRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def add_server(self, record: dict[str, Any]) -> dict[str, Any]:
        server_id = record.get("server_id") or str(uuid4())
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO mcp_servers (
                  server_id, name, transport, enabled, command, args_json, cwd,
                  startup_timeout_seconds, call_timeout_seconds, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                """,
                (
                    server_id,
                    record["name"],
                    record.get("transport", "stdio"),
                    1 if record.get("enabled") else 0,
                    record["command"],
                    _json(record.get("args", [])),
                    record.get("cwd"),
                    record["startup_timeout_seconds"],
                    record["call_timeout_seconds"],
                ),
            )
        server = self.get_server(record["name"])
        if server is None:  # pragma: no cover
            raise RuntimeError("MCP server insert failed")
        return server

    def list_servers(self) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT server_id, name, transport, enabled, command, args_json, cwd,
                       startup_timeout_seconds, call_timeout_seconds, created_at, updated_at
                FROM mcp_servers
                ORDER BY name
                """
            ).fetchall()
        return [_server(row) for row in rows]

    def get_server(self, name: str) -> dict[str, Any] | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT server_id, name, transport, enabled, command, args_json, cwd,
                       startup_timeout_seconds, call_timeout_seconds, created_at, updated_at
                FROM mcp_servers
                WHERE name = ?
                """,
                (name,),
            ).fetchone()
        return _server(row) if row else None

    def remove_server(self, name: str) -> bool:
        with connect(self.database_path) as connection:
            cursor = connection.execute("DELETE FROM mcp_servers WHERE name = ?", (name,))
            return cursor.rowcount > 0

    def set_enabled(self, name: str, enabled: bool) -> bool:
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE mcp_servers
                SET enabled = ?, updated_at = datetime('now')
                WHERE name = ?
                """,
                (1 if enabled else 0, name),
            )
            return cursor.rowcount > 0

    def replace_discovery(self, server_id: str, tools: list[dict[str, Any]]) -> None:
        with connect(self.database_path) as connection:
            names = [tool["remote_name"] for tool in tools]
            if names:
                placeholders = ",".join("?" for _ in names)
                connection.execute(
                    f"""
                    DELETE FROM mcp_discovered_tools
                    WHERE server_id = ? AND remote_name NOT IN ({placeholders})
                    """,
                    (server_id, *names),
                )
            else:
                connection.execute(
                    "DELETE FROM mcp_discovered_tools WHERE server_id = ?",
                    (server_id,),
                )
            for tool in tools:
                connection.execute(
                    """
                    INSERT INTO mcp_discovered_tools (
                      server_id, remote_name, description, input_schema_json,
                      schema_hash, last_seen_at
                    )
                    VALUES (?, ?, ?, ?, ?, datetime('now'))
                    ON CONFLICT(server_id, remote_name) DO UPDATE SET
                      description = excluded.description,
                      input_schema_json = excluded.input_schema_json,
                      schema_hash = excluded.schema_hash,
                      last_seen_at = excluded.last_seen_at
                    """,
                    (
                        server_id,
                        tool["remote_name"],
                        tool.get("description", ""),
                        _json(tool.get("input_schema", {})),
                        tool["schema_hash"],
                    ),
                )

    def list_discovered(self, server_id: str) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT server_id, remote_name, description, input_schema_json,
                       schema_hash, last_seen_at
                FROM mcp_discovered_tools
                WHERE server_id = ?
                ORDER BY remote_name
                """,
                (server_id,),
            ).fetchall()
        return [_discovered(row) for row in rows]

    def get_discovered(self, server_id: str, remote_name: str) -> dict[str, Any] | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT server_id, remote_name, description, input_schema_json,
                       schema_hash, last_seen_at
                FROM mcp_discovered_tools
                WHERE server_id = ? AND remote_name = ?
                """,
                (server_id, remote_name),
            ).fetchone()
        return _discovered(row) if row else None

    def upsert_policy(self, record: dict[str, Any]) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO mcp_tool_policies (
                  server_id, remote_name, enabled, risk, workspace_required,
                  approved_schema_hash, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                ON CONFLICT(server_id, remote_name) DO UPDATE SET
                  enabled = excluded.enabled,
                  risk = excluded.risk,
                  workspace_required = excluded.workspace_required,
                  approved_schema_hash = excluded.approved_schema_hash,
                  updated_at = excluded.updated_at
                """,
                (
                    record["server_id"],
                    record["remote_name"],
                    1 if record.get("enabled", True) else 0,
                    record["risk"],
                    1 if record.get("workspace_required") else 0,
                    record["approved_schema_hash"],
                ),
            )

    def deny_policy(self, server_id: str, remote_name: str) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                UPDATE mcp_tool_policies
                SET enabled = 0, updated_at = datetime('now')
                WHERE server_id = ? AND remote_name = ?
                """,
                (server_id, remote_name),
            )

    def list_policies(self, server_id: str) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT server_id, remote_name, enabled, risk, workspace_required,
                       approved_schema_hash, created_at, updated_at
                FROM mcp_tool_policies
                WHERE server_id = ?
                ORDER BY remote_name
                """,
                (server_id,),
            ).fetchall()
        return [_policy(row) for row in rows]

    def get_policy(self, server_id: str, remote_name: str) -> dict[str, Any] | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT server_id, remote_name, enabled, risk, workspace_required,
                       approved_schema_hash, created_at, updated_at
                FROM mcp_tool_policies
                WHERE server_id = ? AND remote_name = ?
                """,
                (server_id, remote_name),
            ).fetchone()
        return _policy(row) if row else None

    def set_env_ref(self, server_id: str, child_name: str, host_source_name: str) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO mcp_env_refs (
                  server_id, child_name, host_source_name, created_at, updated_at
                )
                VALUES (?, ?, ?, datetime('now'), datetime('now'))
                ON CONFLICT(server_id, child_name) DO UPDATE SET
                  host_source_name = excluded.host_source_name,
                  updated_at = excluded.updated_at
                """,
                (server_id, child_name, host_source_name),
            )

    def remove_env_ref(self, server_id: str, child_name: str) -> bool:
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                "DELETE FROM mcp_env_refs WHERE server_id = ? AND child_name = ?",
                (server_id, child_name),
            )
            return cursor.rowcount > 0

    def list_env_refs(self, server_id: str) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT server_id, child_name, host_source_name, created_at, updated_at
                FROM mcp_env_refs
                WHERE server_id = ?
                ORDER BY child_name
                """,
                (server_id,),
            ).fetchall()
        return [dict(row) for row in rows]


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _server(row) -> dict[str, Any]:
    data = dict(row)
    data["enabled"] = bool(data["enabled"])
    data["args"] = json.loads(data.pop("args_json") or "[]")
    return data


def _discovered(row) -> dict[str, Any]:
    data = dict(row)
    data["input_schema"] = json.loads(data.pop("input_schema_json") or "{}")
    return data


def _policy(row) -> dict[str, Any]:
    data = dict(row)
    data["enabled"] = bool(data["enabled"])
    data["workspace_required"] = bool(data["workspace_required"])
    return data
