from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from einheri.config import McpServerConfig
from einheri.mcp_gateway.models import (
    McpToolCallResult,
    McpToolDescriptor,
    einheri_tool_name,
    import_by_remote,
)


class McpClientError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class LocalStdioMcpClient:
    def __init__(
        self,
        server: McpServerConfig,
        *,
        max_schema_chars: int,
        max_description_chars: int,
        stderr_max_chars: int,
        reusable: bool = False,
    ) -> None:
        self.server = server
        self.max_schema_chars = max_schema_chars
        self.max_description_chars = max_description_chars
        self.stderr_max_chars = stderr_max_chars
        self.reusable = reusable
        self._client_context = None
        self._client = None
        self._reuse_count = 0

    async def discover(self, max_tools: int) -> list[McpToolDescriptor]:
        response = await self._session_request(
            "tools/list",
            {},
            timeout=self.server.startup_timeout_seconds,
        )
        tools = [tool.model_dump(by_alias=True) for tool in response.tools]
        if not isinstance(tools, list):
            raise McpClientError("MCP_PROTOCOL_ERROR", "MCP tools/list returned invalid tools.")
        descriptors: list[McpToolDescriptor] = []
        seen_names: set[str] = set()
        for item in tools[:max_tools]:
            if not isinstance(item, dict):
                continue
            remote_name = str(item.get("name", ""))[:96]
            if not remote_name or remote_name in seen_names:
                continue
            seen_names.add(remote_name)
            imported = import_by_remote(self.server, remote_name)
            schema = _bounded_schema(item.get("inputSchema") or {}, self.max_schema_chars)
            einheri_name = einheri_tool_name(self.server.name, remote_name)
            descriptors.append(
                McpToolDescriptor(
                    server_name=self.server.name,
                    remote_name=remote_name,
                    einheri_name=einheri_name,
                    description=str(item.get("description", ""))[: self.max_description_chars],
                    input_schema=schema,
                    configured=imported is not None,
                    enabled=imported is not None and imported.enabled,
                    risk=imported.risk if imported else "EXTERNAL",
                    workspace_required=imported.workspace_required if imported else False,
                    blocked_reason=None if imported else "UNCONFIGURED",
                )
            )
        return descriptors

    async def call_tool(self, remote_name: str, arguments: dict[str, Any]) -> McpToolCallResult:
        response = await self._session_request(
            "tools/call",
            {"name": remote_name, "arguments": arguments},
            timeout=self.server.call_timeout_seconds,
        )
        result = response.model_dump(by_alias=True)
        encoded = json.dumps(result, sort_keys=True, default=str)
        if len(encoded) > self.server.result_max_chars:
            prefix = encoded[: self.server.result_max_chars]
            return McpToolCallResult(
                success=True,
                content={
                    "truncated_json_prefix": prefix,
                    "truncation": {
                        "truncated": True,
                        "original_chars": len(encoded),
                        "returned_chars": len(prefix),
                    },
                },
                truncated=True,
                original_chars=len(encoded),
                returned_chars=len(prefix),
            )
        is_error = bool(result.get("isError"))
        return McpToolCallResult(
            success=not is_error,
            content=_normalize_result_content(result),
            error_code="MCP_TOOL_ERROR" if is_error else None,
            error_message="MCP tool returned an error." if is_error else None,
            truncated=False,
            original_chars=len(encoded),
            returned_chars=len(encoded),
        )

    async def health(self) -> dict[str, Any]:
        try:
            tools = await self.discover(max_tools=1)
            return {"ok": True, "tools_seen": len(tools)}
        except McpClientError as exc:
            return {"ok": False, "error_code": exc.code, "message": exc.message}

    @property
    def reuse_count(self) -> int:
        return self._reuse_count

    async def close(self) -> None:
        if self._client_context is not None:
            context = self._client_context
            self._client_context = None
            self._client = None
            try:
                await asyncio.wait_for(context.__aexit__(None, None, None), timeout=2)
            except TimeoutError:
                return

    async def invalidate(self) -> None:
        await self.close()

    async def _session_request(self, operation: str, params: dict[str, Any], timeout: float) -> Any:
        executable = _resolve_executable(self.server.command)
        env = _minimal_env(self.server.env)
        _preserve_python_venv(executable, env)
        server_params = StdioServerParameters(
            command=executable,
            args=self.server.args,
            env=env,
            cwd=self.server.cwd or Path.cwd(),
        )
        try:
            if self.reusable:
                if self._client is None:
                    context = Client(
                        stdio_client(server_params),
                        read_timeout_seconds=timeout,
                    )
                    self._client = await context.__aenter__()
                    self._client_context = context
                else:
                    self._reuse_count += 1
                return await self._client_request(self._client, operation, params, timeout)
            async with Client(
                stdio_client(server_params),
                read_timeout_seconds=timeout,
            ) as client:
                return await self._client_request(client, operation, params, timeout)
        except TimeoutError as exc:
            await self.invalidate()
            raise McpClientError("MCP_TIMEOUT", "MCP server timed out.") from exc
        except FileNotFoundError as exc:
            await self.invalidate()
            raise McpClientError("MCP_EXECUTABLE_NOT_FOUND", "MCP executable not found.") from exc
        except Exception as exc:
            await self.invalidate()
            raise McpClientError("MCP_PROCESS_FAILED", "MCP SDK operation failed.") from exc

    async def _client_request(
        self,
        client,
        operation: str,
        params: dict[str, Any],
        timeout: float,
    ) -> Any:
        if operation == "tools/list":
            return await asyncio.wait_for(client.list_tools(), timeout=timeout)
        if operation == "tools/call":
            return await asyncio.wait_for(
                client.call_tool(
                    params["name"],
                    params.get("arguments") or {},
                    read_timeout_seconds=timeout,
                ),
                timeout=timeout,
            )
        raise McpClientError("MCP_PROTOCOL_ERROR", "Unknown MCP operation.")


def _resolve_executable(command: str) -> str:
    if "/" in command:
        path = Path(command).expanduser()
        if not path.exists():
            raise McpClientError("MCP_EXECUTABLE_NOT_FOUND", "MCP executable not found.")
        return str(path.absolute())
    resolved = shutil.which(command, path=os.environ.get("PATH", ""))
    if resolved is None:
        raise McpClientError("MCP_EXECUTABLE_NOT_FOUND", "MCP executable not found.")
    return resolved


def _minimal_env(configured: dict[str, str]) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": os.environ.get("HOME", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TMPDIR": os.environ.get("TMPDIR", ""),
        "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR", ""),
    }
    if sys.platform != "win32":
        env.pop("SYSTEMROOT", None)
    env.update(configured)
    return {key: value for key, value in env.items() if value is not None}


def _preserve_python_venv(executable: str, env: dict[str, str]) -> None:
    path = Path(executable)
    if path.name not in {"python", "python3"} or path.parent.name != "bin":
        return
    venv = path.parent.parent
    site_packages = (
        venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    )
    if not site_packages.is_dir():
        return
    env.setdefault("VIRTUAL_ENV", venv.as_posix())
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{site_packages.as_posix()}{os.pathsep}{existing}"
        if existing
        else site_packages.as_posix()
    )


def _bounded_schema(value: Any, max_chars: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {"type": "object", "properties": {}}
    encoded = json.dumps(value, sort_keys=True, default=str)
    if len(encoded) <= max_chars:
        return value
    return {"type": "object", "properties": {}, "x-einheri-blocked": "schema_too_large"}


def _normalize_result_content(result: dict[str, Any]) -> dict[str, Any]:
    content = result.get("content")
    if isinstance(content, list):
        return {"content": content}
    if isinstance(content, dict):
        return content
    return {"result": result}
