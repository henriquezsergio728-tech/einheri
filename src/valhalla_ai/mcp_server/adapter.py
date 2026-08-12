from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.mcpserver.tools.base import Tool
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel, create_model

from valhalla_ai.mcp_server.auth import current_client_identity
from valhalla_ai.mcp_server.authorization import McpClientAuthorizationService
from valhalla_ai.storage.workspace import Workspace
from valhalla_ai.tools.executor import ToolExecutor
from valhalla_ai.tools.models import (
    ToolDefinition,
    ToolExecutionContext,
    ToolExecutionStatus,
    ToolInvocation,
)


def build_mcp_tool(
    definition: ToolDefinition,
    executor: ToolExecutor,
    workspace: Workspace,
    *,
    transport: str,
    concurrency_limiter: Any | None = None,
    authorization_service: McpClientAuthorizationService | None = None,
) -> Tool:
    spec = definition.spec

    async def handler(**arguments: Any) -> dict[str, Any] | CallToolResult:
        if concurrency_limiter is None:
            return await _execute_tool(
                definition,
                executor,
                workspace,
                transport,
                arguments,
                authorization_service,
            )
        async with concurrency_limiter:
            return await _execute_tool(
                definition,
                executor,
                workspace,
                transport,
                arguments,
                authorization_service,
            )

    return Tool(
        fn=handler,
        name=spec.name,
        description=spec.description,
        parameters=spec.input_schema,
        fn_metadata=FuncMetadata(arg_model=_sdk_arg_model(definition.input_model)),
        is_async=True,
    )


async def _execute_tool(
    definition: ToolDefinition,
    executor: ToolExecutor,
    workspace: Workspace,
    transport: str,
    arguments: dict[str, Any],
    authorization_service: McpClientAuthorizationService | None,
) -> dict[str, Any] | CallToolResult:
    spec = definition.spec
    access_token = get_access_token()
    identity = current_client_identity(access_token)
    authenticated = access_token is not None
    client_metadata = identity.audit_metadata() if identity else {}
    if authorization_service is not None:
        decision = authorization_service.authorize(identity, spec.name)
        if not decision.allowed:
            authorization_service.audit_denial(
                identity=identity,
                decision=decision,
                tool_name=spec.name,
                transport=transport,
            )
            payload = {
                "tool_name": spec.name,
                "status": "denied",
                "content": {},
                "error_code": "MCP_CLIENT_TOOL_NOT_GRANTED",
                "error_message": "MCP tool is not available for this client.",
            }
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=json.dumps(payload, sort_keys=True, separators=(",", ":")),
                    )
                ],
                is_error=True,
            )
    call_id = f"mcp-server-{uuid4()}"
    result = await executor.execute(
        ToolInvocation(tool_call_id=call_id, name=spec.name, arguments=arguments),
        ToolExecutionContext(
            request_id=call_id,
            tool_call_id=call_id,
            workspace=workspace,
            workspace_root=Path(workspace.canonical_root),
            sensitivity="private",
            execution_mode="local_only",
            caller_cwd=Path(workspace.canonical_root),
            allow_mutations=False,
            caller="mcp_server",
            transport=transport,
            authenticated=authenticated,
            client_identity=client_metadata,
            authorization={
                "outcome": "allowed",
                "principal_id": decision.principal.principal_id,
                "client_alias": decision.principal.alias,
                "grant_tool": spec.name,
            }
            if authorization_service is not None and decision.principal
            else {},
        ),
        tools_enabled=True,
        allow_mutations=False,
    )
    payload = {
        "tool_name": result.tool_name,
        "status": result.status.value,
        "content": result.content,
        "error_code": result.error_code,
        "error_message": result.error_message,
        "truncated": result.truncated,
        "original_chars": result.original_chars,
        "returned_chars": result.returned_chars,
        "duration_ms": result.duration_ms,
    }
    if result.status != ToolExecutionStatus.SUCCEEDED:
        return CallToolResult(
            content=[
                TextContent(
                    type="text",
                    text=json.dumps(payload, sort_keys=True, separators=(",", ":")),
                )
            ],
            is_error=True,
        )
    return payload


def _sdk_arg_model(input_model: type[BaseModel]) -> type[ArgModelBase]:
    fields: dict[str, Any] = {}
    for name, field in input_model.model_fields.items():
        fields[name] = (field.annotation, field)
    return create_model(
        f"McpServer{input_model.__name__}",
        __base__=ArgModelBase,
        **fields,
    )
