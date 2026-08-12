from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from valhalla_ai.storage.database import connect, initialize


@dataclass(frozen=True)
class McpServerExportRecord:
    tool_name: str
    enabled: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class McpServerPrincipalRecord:
    principal_id: str
    alias: str
    issuer: str
    client_id: str
    match_mode: str
    subject_hash: str | None
    enabled: bool
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class McpServerGrantRecord:
    grant_id: str
    principal_id: str
    tool_name: str
    enabled: bool
    approved_schema_hash: str
    expires_at: str | None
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


class McpServerPrincipalRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def list(self) -> list[McpServerPrincipalRecord]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT principal_id, alias, issuer, client_id, match_mode, subject_hash,
                       enabled, created_at, updated_at
                FROM mcp_server_principals
                ORDER BY alias ASC
                """
            ).fetchall()
        return [_principal(row) for row in rows]

    def get_by_alias(self, alias: str) -> McpServerPrincipalRecord | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT principal_id, alias, issuer, client_id, match_mode, subject_hash,
                       enabled, created_at, updated_at
                FROM mcp_server_principals
                WHERE alias = ?
                """,
                (alias,),
            ).fetchone()
        return _principal(row) if row else None

    def resolve(
        self, issuer: str, client_id: str, subject_hash: str | None
    ) -> McpServerPrincipalRecord | None:
        with connect(self.database_path) as connection:
            subject_row = (
                connection.execute(
                    """
                    SELECT principal_id, alias, issuer, client_id, match_mode, subject_hash,
                           enabled, created_at, updated_at
                    FROM mcp_server_principals
                    WHERE issuer = ? AND client_id = ? AND match_mode = 'SUBJECT'
                      AND subject_hash = ?
                    """,
                    (issuer, client_id, subject_hash),
                ).fetchone()
                if subject_hash
                else None
            )
            if subject_row:
                return _principal(subject_row)
            client_row = connection.execute(
                """
                SELECT principal_id, alias, issuer, client_id, match_mode, subject_hash,
                       enabled, created_at, updated_at
                FROM mcp_server_principals
                WHERE issuer = ? AND client_id = ? AND match_mode = 'CLIENT'
                  AND subject_hash IS NULL
                """,
                (issuer, client_id),
            ).fetchone()
        return _principal(client_row) if client_row else None

    def create(
        self,
        *,
        alias: str,
        issuer: str,
        client_id: str,
        match_mode: str,
        subject_hash: str | None,
    ) -> McpServerPrincipalRecord:
        now = _now()
        principal_id = str(uuid4())
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO mcp_server_principals (
                  principal_id, alias, issuer, client_id, match_mode, subject_hash,
                  enabled, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (principal_id, alias, issuer, client_id, match_mode, subject_hash, now, now),
            )
        item = self.get_by_alias(alias)
        assert item is not None
        return item

    def set_enabled(self, alias: str, enabled: bool) -> McpServerPrincipalRecord:
        now = _now()
        with connect(self.database_path) as connection:
            connection.execute(
                """
                UPDATE mcp_server_principals
                SET enabled = ?, updated_at = ?
                WHERE alias = ?
                """,
                (int(enabled), now, alias),
            )
        item = self.get_by_alias(alias)
        if item is None:
            raise KeyError(alias)
        return item

    def delete(self, alias: str) -> None:
        with connect(self.database_path) as connection:
            connection.execute("DELETE FROM mcp_server_principals WHERE alias = ?", (alias,))


class McpServerGrantRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def list_for_principal(self, principal_id: str) -> list[McpServerGrantRecord]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT grant_id, principal_id, tool_name, enabled, approved_schema_hash,
                       expires_at, created_at, updated_at
                FROM mcp_server_grants
                WHERE principal_id = ?
                ORDER BY tool_name ASC
                """,
                (principal_id,),
            ).fetchall()
        return [_grant(row) for row in rows]

    def enabled_for_principal(self, principal_id: str) -> list[McpServerGrantRecord]:
        return [grant for grant in self.list_for_principal(principal_id) if grant.enabled]

    def set_grant(
        self,
        *,
        principal_id: str,
        tool_name: str,
        approved_schema_hash: str,
        expires_at: str | None = None,
    ) -> McpServerGrantRecord:
        now = _now()
        grant_id = str(uuid4())
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO mcp_server_grants (
                  grant_id, principal_id, tool_name, enabled, approved_schema_hash,
                  expires_at, created_at, updated_at
                )
                VALUES (?, ?, ?, 1, ?, ?, ?, ?)
                ON CONFLICT(principal_id, tool_name) DO UPDATE SET
                  enabled = 1,
                  approved_schema_hash = excluded.approved_schema_hash,
                  expires_at = excluded.expires_at,
                  updated_at = excluded.updated_at
                """,
                (grant_id, principal_id, tool_name, approved_schema_hash, expires_at, now, now),
            )
        return self.require(principal_id, tool_name)

    def set_enabled(self, principal_id: str, tool_name: str, enabled: bool) -> McpServerGrantRecord:
        now = _now()
        with connect(self.database_path) as connection:
            connection.execute(
                """
                UPDATE mcp_server_grants
                SET enabled = ?, updated_at = ?
                WHERE principal_id = ? AND tool_name = ?
                """,
                (int(enabled), now, principal_id, tool_name),
            )
        return self.require(principal_id, tool_name)

    def require(self, principal_id: str, tool_name: str) -> McpServerGrantRecord:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT grant_id, principal_id, tool_name, enabled, approved_schema_hash,
                       expires_at, created_at, updated_at
                FROM mcp_server_grants
                WHERE principal_id = ? AND tool_name = ?
                """,
                (principal_id, tool_name),
            ).fetchone()
        if row is None:
            raise KeyError(tool_name)
        return _grant(row)


def _record(row) -> McpServerExportRecord:
    return McpServerExportRecord(
        tool_name=row["tool_name"],
        enabled=bool(row["enabled"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _principal(row) -> McpServerPrincipalRecord:
    return McpServerPrincipalRecord(
        principal_id=row["principal_id"],
        alias=row["alias"],
        issuer=row["issuer"],
        client_id=row["client_id"],
        match_mode=row["match_mode"],
        subject_hash=row["subject_hash"],
        enabled=bool(row["enabled"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _grant(row) -> McpServerGrantRecord:
    return McpServerGrantRecord(
        grant_id=row["grant_id"],
        principal_id=row["principal_id"],
        tool_name=row["tool_name"],
        enabled=bool(row["enabled"]),
        approved_schema_hash=row["approved_schema_hash"],
        expires_at=row["expires_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _now() -> str:
    return datetime.now(UTC).isoformat()
