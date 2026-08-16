from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from einheri.config import McpServerConfig, Settings
from einheri.mcp_gateway.client import LocalStdioMcpClient, McpClientError
from einheri.mcp_gateway.models import McpToolCallResult


@dataclass
class _SessionEntry:
    fingerprint: str
    client: LocalStdioMcpClient
    lock: asyncio.Lock
    created_at: float
    last_used_at: float
    broken: bool = False


class McpSessionManager:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = asyncio.Lock()
        self._sessions: dict[str, _SessionEntry] = {}
        self._session_creations_total = 0
        self._session_reuses_total = 0
        self._reconnects_total = 0
        self._session_failures_total = 0

    async def call_tool(
        self,
        server: McpServerConfig,
        remote_name: str,
        arguments: dict[str, Any],
    ) -> McpToolCallResult:
        entry = await self._entry(server)
        async with entry.lock:
            try:
                result = await entry.client.call_tool(remote_name, arguments)
            except McpClientError:
                entry.broken = True
                self._session_failures_total += 1
                raise
            entry.last_used_at = time.monotonic()
            return result

    async def close(self) -> None:
        async with self._lock:
            entries = list(self._sessions.values())
            self._sessions.clear()
        for entry in entries:
            await entry.client.close()

    def metrics_snapshot(self) -> dict[str, int]:
        return {
            "mcp_session_creations_total": self._session_creations_total,
            "mcp_session_reuses_total": self._session_reuses_total,
            "mcp_reconnects_total": self._reconnects_total,
            "mcp_session_failures_total": self._session_failures_total,
            "mcp_active_sessions": len(self._sessions),
        }

    async def _entry(self, server: McpServerConfig) -> _SessionEntry:
        fingerprint = mcp_transport_fingerprint(server)
        stale_entry = None
        async with self._lock:
            entry = self._sessions.get(server.name)
            if entry and entry.fingerprint == fingerprint and not entry.broken:
                self._session_reuses_total += 1
                return entry
            if entry is not None:
                stale_entry = entry
                self._sessions.pop(server.name, None)
                self._reconnects_total += 1
            client = LocalStdioMcpClient(
                server,
                max_schema_chars=self.settings.mcp.max_schema_chars,
                max_description_chars=self.settings.mcp.max_description_chars,
                stderr_max_chars=self.settings.mcp.stderr_max_chars,
                reusable=True,
            )
            now = time.monotonic()
            entry = _SessionEntry(
                fingerprint=fingerprint,
                client=client,
                lock=asyncio.Lock(),
                created_at=now,
                last_used_at=now,
            )
            self._sessions[server.name] = entry
            self._session_creations_total += 1
        if stale_entry is not None:
            await stale_entry.client.close()
        return entry


def mcp_transport_fingerprint(server: McpServerConfig) -> str:
    payload = {
        "name": server.name,
        "transport": server.transport,
        "command": server.command,
        "args": server.args,
        "cwd": _path_value(server.cwd),
        "env": dict(sorted(server.env.items())),
        "startup_timeout_seconds": server.startup_timeout_seconds,
        "call_timeout_seconds": server.call_timeout_seconds,
        "result_max_chars": server.result_max_chars,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _path_value(path: Path | None) -> str | None:
    return path.as_posix() if path else None
