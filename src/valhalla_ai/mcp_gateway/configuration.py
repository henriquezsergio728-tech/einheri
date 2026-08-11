from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from valhalla_ai.config import McpServerConfig, Settings
from valhalla_ai.mcp_gateway.client import LocalStdioMcpClient
from valhalla_ai.mcp_gateway.models import McpToolDescriptor, valhalla_tool_name
from valhalla_ai.storage.mcp import McpConfigurationRepository

READ_ONLY = "READ_ONLY"


class McpConfigurationError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class McpConfigurationService:
    def __init__(self, settings: Settings, environ: dict[str, str] | None = None) -> None:
        self.settings = settings
        self.environ = environ if environ is not None else os.environ
        self.repository = McpConfigurationRepository(settings.storage.database_path)

    @property
    def config_source(self) -> str:
        return "environment_override" if self.override_active else "persistent"

    @property
    def override_active(self) -> bool:
        return bool(self.environ.get("VALHALLA_AI_MCP_SERVERS_JSON"))

    def require_mutable(self) -> None:
        if self.override_active:
            raise McpConfigurationError(
                "MCP_CONFIG_OVERRIDE_ACTIVE",
                "VALHALLA_AI_MCP_SERVERS_JSON is active; persistent MCP config is read-only.",
            )

    def add_server(
        self,
        name: str,
        command: str,
        args: list[str],
        cwd: str | None = None,
        *,
        startup_timeout_seconds: float | None = None,
        call_timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        self.require_mutable()
        executable = resolve_executable(command)
        canonical_cwd = Path(cwd).expanduser().resolve().as_posix() if cwd else None
        if cwd and not Path(canonical_cwd).is_dir():
            raise McpConfigurationError("MCP_CWD_INVALID", "MCP cwd does not exist.")
        try:
            startup_timeout = (
                startup_timeout_seconds
                if startup_timeout_seconds is not None
                else self.settings.mcp.servers[0].startup_timeout_seconds
                if self.settings.mcp.servers
                else 5
            )
            call_timeout = (
                call_timeout_seconds
                if call_timeout_seconds is not None
                else self.settings.mcp.servers[0].call_timeout_seconds
                if self.settings.mcp.servers
                else 5
            )
            server = McpServerConfig(
                name=name,
                transport="stdio",
                enabled=False,
                command=executable,
                args=args,
                cwd=Path(canonical_cwd) if canonical_cwd else None,
                startup_timeout_seconds=startup_timeout,
                call_timeout_seconds=call_timeout,
            )
        except ValidationError as exc:
            raise McpConfigurationError("MCP_CONFIG_INVALID", str(exc)) from exc
        try:
            return self.repository.add_server(
                {
                    "name": server.name,
                    "transport": server.transport,
                    "enabled": False,
                    "command": server.command,
                    "args": server.args,
                    "cwd": server.cwd.as_posix() if server.cwd else None,
                    "startup_timeout_seconds": server.startup_timeout_seconds,
                    "call_timeout_seconds": server.call_timeout_seconds,
                }
            )
        except sqlite3.IntegrityError as exc:
            raise McpConfigurationError(
                "MCP_SERVER_EXISTS",
                "MCP server name already exists.",
            ) from exc

    def remove_server(self, name: str) -> None:
        self.require_mutable()
        if not self.repository.remove_server(name):
            raise McpConfigurationError("MCP_SERVER_NOT_FOUND", "MCP server not found.")

    def set_enabled(self, name: str, enabled: bool) -> None:
        self.require_mutable()
        if not self.repository.set_enabled(name, enabled):
            raise McpConfigurationError("MCP_SERVER_NOT_FOUND", "MCP server not found.")

    def list_servers(self) -> list[dict[str, Any]]:
        if self.override_active:
            return [
                {
                    "server_id": None,
                    "name": server.name,
                    "transport": server.transport,
                    "enabled": server.enabled,
                    "command": server.command,
                    "args": server.args,
                    "cwd": server.cwd.as_posix() if server.cwd else None,
                    "allowed_tools": len([tool for tool in server.tools if tool.enabled]),
                    "discovered_tools": None,
                    "config_source": self.config_source,
                }
                for server in self.settings.mcp.servers
            ]
        servers = []
        for server in self.repository.list_servers():
            tools = self.tool_states(server["name"])
            servers.append(
                {
                    **server,
                    "allowed_tools": len([tool for tool in tools if tool["state"] == "ALLOWED"]),
                    "discovered_tools": len(self.repository.list_discovered(server["server_id"])),
                    "config_source": self.config_source,
                }
            )
        return servers

    def inspect_server(self, name: str) -> dict[str, Any]:
        if self.override_active:
            for server in self.settings.mcp.servers:
                if server.name == name:
                    return {
                        "server_id": None,
                        "name": server.name,
                        "transport": server.transport,
                        "enabled": server.enabled,
                        "command": server.command,
                        "args_count": len(server.args),
                        "args": server.args,
                        "cwd": server.cwd.as_posix() if server.cwd else None,
                        "startup_timeout_seconds": server.startup_timeout_seconds,
                        "call_timeout_seconds": server.call_timeout_seconds,
                        "env_refs": [],
                        "configured_env_keys": sorted(server.env),
                        "allowed_tools": len([tool for tool in server.tools if tool.enabled]),
                        "discovered_tools": None,
                        "last_refresh": None,
                        "config_source": self.config_source,
                    }
            raise McpConfigurationError("MCP_SERVER_NOT_FOUND", "MCP server not found.")
        server = self._server(name)
        discovered = self.repository.list_discovered(server["server_id"])
        env_refs = self.env_refs(name)
        return {
            **server,
            "args_count": len(server["args"]),
            "env_refs": env_refs,
            "configured_env_keys": [],
            "allowed_tools": len(
                [tool for tool in self.tool_states(name) if tool["state"] == "ALLOWED"]
            ),
            "discovered_tools": len(discovered),
            "last_refresh": max((tool["last_seen_at"] for tool in discovered), default=None),
            "config_source": self.config_source,
        }

    async def refresh(self, name: str) -> list[dict[str, Any]]:
        self.require_mutable()
        server = self._server(name)
        config = self.runtime_server(name, require_enabled=False)
        client = LocalStdioMcpClient(
            config,
            max_schema_chars=self.settings.mcp.max_schema_chars,
            max_description_chars=self.settings.mcp.max_description_chars,
            stderr_max_chars=self.settings.mcp.stderr_max_chars,
        )
        descriptors = await client.discover(self.settings.mcp.max_tools_per_server)
        rows = [
            {
                "remote_name": descriptor.remote_name,
                "description": descriptor.description,
                "input_schema": descriptor.input_schema,
                "schema_hash": schema_hash(descriptor.input_schema),
            }
            for descriptor in descriptors
        ]
        self.repository.replace_discovery(server["server_id"], rows)
        return self.tool_states(name)

    def allow_tool(self, server_name: str, remote_name: str, risk: str) -> dict[str, Any]:
        self.require_mutable()
        if risk != READ_ONLY:
            raise McpConfigurationError(
                "MCP_RISK_NOT_ALLOWED",
                "Phase 4E only allows READ_ONLY MCP tools.",
            )
        server = self._server(server_name)
        discovered = self.repository.get_discovered(server["server_id"], remote_name)
        if discovered is None:
            raise McpConfigurationError(
                "MCP_TOOL_NOT_DISCOVERED",
                "Run mcp refresh before allowing this tool.",
            )
        self.repository.upsert_policy(
            {
                "server_id": server["server_id"],
                "remote_name": remote_name,
                "enabled": True,
                "risk": READ_ONLY,
                "workspace_required": False,
                "approved_schema_hash": discovered["schema_hash"],
            }
        )
        state = self.tool_state(server, discovered)
        return state

    def deny_tool(self, server_name: str, remote_name: str) -> None:
        self.require_mutable()
        server = self._server(server_name)
        self.repository.deny_policy(server["server_id"], remote_name)

    def set_env_ref(self, server_name: str, child_name: str, host_source_name: str) -> None:
        self.require_mutable()
        server = self._server(server_name)
        validate_env_name(child_name)
        validate_env_name(host_source_name)
        self.repository.set_env_ref(server["server_id"], child_name, host_source_name)

    def remove_env_ref(self, server_name: str, child_name: str) -> None:
        self.require_mutable()
        server = self._server(server_name)
        if not self.repository.remove_env_ref(server["server_id"], child_name):
            raise McpConfigurationError(
                "MCP_ENV_REFERENCE_NOT_FOUND",
                "MCP env reference not found.",
            )

    def env_refs(self, server_name: str) -> list[dict[str, Any]]:
        server = self._server(server_name)
        refs = self.repository.list_env_refs(server["server_id"])
        return [
            {
                **ref,
                "host_set": ref["host_source_name"] in self.environ,
            }
            for ref in refs
        ]

    def tool_states(self, server_name: str) -> list[dict[str, Any]]:
        server = self._server(server_name)
        discovered = {
            tool["remote_name"]: tool
            for tool in self.repository.list_discovered(server["server_id"])
        }
        policies = {
            policy["remote_name"]: policy
            for policy in self.repository.list_policies(server["server_id"])
        }
        names = sorted(set(discovered) | set(policies))
        return [self.tool_state(server, discovered.get(name), policies.get(name)) for name in names]

    def tool_state(
        self,
        server: dict[str, Any],
        discovered: dict[str, Any] | None,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        policy = policy or (
            self.repository.get_policy(server["server_id"], discovered["remote_name"])
            if discovered
            else None
        )
        remote_name = (
            discovered["remote_name"] if discovered else policy["remote_name"] if policy else ""
        )
        if not server["enabled"] and policy and policy["enabled"]:
            state = "SERVER_DISABLED"
        elif discovered is None and policy:
            state = "MISSING"
        elif not policy or not policy["enabled"] or policy["risk"] != READ_ONLY:
            state = "BLOCKED"
        elif discovered and policy["approved_schema_hash"] != discovered["schema_hash"]:
            state = "SCHEMA_CHANGED"
        else:
            state = "ALLOWED"
        return {
            "server_name": server["name"],
            "remote_name": remote_name,
            "valhalla_name": valhalla_tool_name(server["name"], remote_name),
            "description": discovered.get("description", "") if discovered else "",
            "input_schema": discovered.get("input_schema", {}) if discovered else {},
            "schema_hash": discovered.get("schema_hash") if discovered else None,
            "approved_schema_hash": policy.get("approved_schema_hash") if policy else None,
            "risk": policy.get("risk") if policy else None,
            "workspace_required": bool(policy.get("workspace_required")) if policy else False,
            "state": state,
            "last_seen_at": discovered.get("last_seen_at") if discovered else None,
        }

    def importable_tools(self) -> list[tuple[McpServerConfig, McpToolDescriptor]]:
        if self.override_active:
            return []
        imported = []
        for server in self.repository.list_servers():
            if not server["enabled"]:
                continue
            if self._missing_env_refs(server["server_id"]):
                continue
            runtime_server = self.runtime_server(server["name"])
            for state in self.tool_states(server["name"]):
                if state["state"] != "ALLOWED" or state["risk"] != READ_ONLY:
                    continue
                imported.append(
                    (
                        runtime_server,
                        McpToolDescriptor(
                            server_name=server["name"],
                            remote_name=state["remote_name"],
                            valhalla_name=state["valhalla_name"],
                            description=state["description"],
                            input_schema=state["input_schema"],
                            configured=True,
                            enabled=True,
                            risk=READ_ONLY,
                            workspace_required=state["workspace_required"],
                        ),
                    )
                )
        return imported

    def runtime_server(self, name: str, *, require_enabled: bool = True) -> McpServerConfig:
        if self.override_active:
            for server in self.settings.mcp.servers:
                if server.name == name:
                    if require_enabled and not server.enabled:
                        raise McpConfigurationError(
                            "MCP_SERVER_DISABLED",
                            "MCP server is disabled.",
                        )
                    return server
            raise McpConfigurationError("MCP_SERVER_NOT_FOUND", "MCP server not found.")
        server = self._server(name)
        if require_enabled and not server["enabled"]:
            raise McpConfigurationError("MCP_SERVER_DISABLED", "MCP server is disabled.")
        env = self._resolved_env_refs(server["server_id"])
        return McpServerConfig(
            name=server["name"],
            transport="stdio",
            enabled=server["enabled"],
            command=server["command"],
            args=server["args"],
            cwd=Path(server["cwd"]) if server["cwd"] else None,
            env=env,
            tools=[],
            startup_timeout_seconds=server["startup_timeout_seconds"],
            call_timeout_seconds=server["call_timeout_seconds"],
        )

    def _server(self, name: str) -> dict[str, Any]:
        server = self.repository.get_server(name)
        if server is None:
            raise McpConfigurationError("MCP_SERVER_NOT_FOUND", "MCP server not found.")
        return server

    def _missing_env_refs(self, server_id: str) -> list[str]:
        refs = self.repository.list_env_refs(server_id)
        return [
            ref["host_source_name"] for ref in refs if ref["host_source_name"] not in self.environ
        ]

    def _resolved_env_refs(self, server_id: str) -> dict[str, str]:
        env = {}
        for ref in self.repository.list_env_refs(server_id):
            value = self.environ.get(ref["host_source_name"])
            if value is None:
                raise McpConfigurationError(
                    "MCP_ENV_REFERENCE_MISSING",
                    f"Missing host environment variable: {ref['host_source_name']}",
                )
            env[ref["child_name"]] = value
        return env


def resolve_executable(command: str) -> str:
    clean = command.strip()
    if not clean:
        raise McpConfigurationError("MCP_COMMAND_INVALID", "MCP command cannot be empty.")
    if "://" in clean:
        raise McpConfigurationError("MCP_COMMAND_INVALID", "Remote MCP URLs are not supported.")
    if any(token in clean for token in (";", "|", "&", "$(", "`", "\n")):
        raise McpConfigurationError("MCP_COMMAND_INVALID", "MCP command cannot use shell syntax.")
    if "/" in clean:
        path = Path(clean).expanduser()
        if not path.exists() or not path.is_file():
            raise McpConfigurationError("MCP_EXECUTABLE_NOT_FOUND", "MCP executable not found.")
        return path.absolute().as_posix()
    resolved = shutil.which(clean)
    if resolved is None:
        raise McpConfigurationError("MCP_EXECUTABLE_NOT_FOUND", "MCP executable not found.")
    return Path(resolved).resolve().as_posix()


def schema_hash(schema: dict[str, Any]) -> str:
    encoded = json.dumps(schema, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def validate_env_name(value: str) -> None:
    if not value or not value.replace("_", "").isalnum() or value[0].isdigit():
        raise McpConfigurationError(
            "MCP_ENV_NAME_INVALID",
            "Environment names must be shell-style names.",
        )
