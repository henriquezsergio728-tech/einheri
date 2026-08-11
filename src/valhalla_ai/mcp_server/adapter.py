from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from mcp.server.mcpserver.tools.base import Tool
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp_types import CallToolResult, TextContent
from pydantic import BaseModel, create_model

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
) -> Tool:
    spec = definition.spec

    async def handler(**arguments: Any) -> dict[str, Any] | CallToolResult:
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

    return Tool(
        fn=handler,
        name=spec.name,
        description=spec.description,
        parameters=spec.input_schema,
        fn_metadata=FuncMetadata(arg_model=_sdk_arg_model(definition.input_model)),
        is_async=True,
    )


def _sdk_arg_model(input_model: type[BaseModel]) -> type[ArgModelBase]:
    fields: dict[str, Any] = {}
    for name, field in input_model.model_fields.items():
        fields[name] = (field.annotation, field)
    return create_model(
        f"McpServer{input_model.__name__}",
        __base__=ArgModelBase,
        **fields,
    )
