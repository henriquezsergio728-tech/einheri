from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from valhalla_ai.config import McpServerConfig, McpToolImportConfig


class McpToolDescriptor(BaseModel):
    server_name: str
    remote_name: str
    valhalla_name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    configured: bool = False
    enabled: bool = False
    risk: str = "EXTERNAL"
    workspace_required: bool = False
    blocked_reason: str | None = None


class McpToolCallResult(BaseModel):
    success: bool
    content: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    truncated: bool = False
    original_chars: int | None = None
    returned_chars: int | None = None


class McpServerRegistry(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    servers: dict[str, McpServerConfig]

    @classmethod
    def from_settings(cls, servers: list[McpServerConfig]) -> McpServerRegistry:
        return cls(servers={server.name: server for server in servers})

    def list(self) -> list[McpServerConfig]:
        return [self.servers[name] for name in sorted(self.servers)]

    def get(self, name: str) -> McpServerConfig | None:
        return self.servers.get(name)

    def enabled(self) -> list[McpServerConfig]:
        return [server for server in self.list() if server.enabled]


def valhalla_tool_name(server_name: str, remote_name: str) -> str:
    clean = "".join(char if char.isalnum() else "_" for char in remote_name.lower())
    clean = "_".join(part for part in clean.split("_") if part)[:64]
    return f"mcp.{server_name}.{clean or 'tool'}"


def import_by_remote(
    server: McpServerConfig,
    remote_name: str,
) -> McpToolImportConfig | None:
    for item in server.tools:
        if item.remote_name == remote_name and item.enabled:
            return item
    return None
