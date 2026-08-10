from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from valhalla_ai.storage.tools import ToolExecutionRepository
from valhalla_ai.tools.models import (
    ToolExecutionContext,
    ToolExecutionStatus,
    ToolInvocation,
    ToolPolicyReason,
    ToolResult,
)
from valhalla_ai.tools.policy import ToolPolicy
from valhalla_ai.tools.registry import ToolRegistry


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: ToolPolicy,
        audit: ToolExecutionRepository,
        *,
        timeout_seconds: float,
        result_max_chars: int,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.audit = audit
        self.timeout_seconds = timeout_seconds
        self.result_max_chars = result_max_chars

    async def execute(
        self,
        invocation: ToolInvocation,
        context: ToolExecutionContext,
        *,
        tools_enabled: bool,
    ) -> ToolResult:
        started = datetime.now(UTC)
        started_perf = time.perf_counter()
        execution_id = str(uuid4())
        definition = self.registry.get(invocation.name)
        spec = definition.spec if definition else None
        decision = self.policy.authorize(spec, context, tools_enabled=tools_enabled)
        input_metadata = _input_metadata(invocation.arguments)
        if not decision.allowed:
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.DENIED,
                error_code=decision.reason.value,
                error_message=decision.reason.value,
                duration_ms=_elapsed(started_perf),
            )
            self._record(
                execution_id,
                context,
                invocation.name,
                spec.risk.value if spec else "UNKNOWN",
                result,
                started,
                decision.approval_required,
                decision.approval_state,
                input_metadata,
            )
            return result

        assert definition is not None
        try:
            parsed = definition.input_model.model_validate(invocation.arguments)
        except ValidationError as exc:
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.FAILED,
                error_code=ToolPolicyReason.TOOL_SCHEMA_INVALID.value,
                error_message="Tool input did not match schema.",
                content={"errors": _validation_errors(exc)},
                duration_ms=_elapsed(started_perf),
            )
            self._record(
                execution_id,
                context,
                invocation.name,
                definition.spec.risk.value,
                result,
                started,
                False,
                "not_required",
                input_metadata,
            )
            return result

        try:
            content = await asyncio.wait_for(
                definition.handler(parsed, context),
                timeout=self.timeout_seconds,
            )
            content, truncation = _bounded_content(content, self.result_max_chars)
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.SUCCEEDED,
                content=content,
                truncated=truncation["truncated"],
                original_chars=truncation["original_chars"],
                returned_chars=truncation["returned_chars"],
                duration_ms=_elapsed(started_perf),
            )
        except TimeoutError:
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.TIMEOUT,
                error_code="TOOL_TIMEOUT",
                error_message="Tool execution timed out.",
                duration_ms=_elapsed(started_perf),
            )
        except Exception:
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.FAILED,
                error_code="TOOL_EXECUTION_FAILED",
                error_message="Tool execution failed.",
                duration_ms=_elapsed(started_perf),
            )
        self._record(
            execution_id,
            context,
            invocation.name,
            definition.spec.risk.value,
            result,
            started,
            False,
            "not_required",
            input_metadata,
        )
        return result

    def limit_exceeded(
        self,
        invocation: ToolInvocation,
        context: ToolExecutionContext,
    ) -> ToolResult:
        started = datetime.now(UTC)
        result = ToolResult(
            tool_call_id=invocation.tool_call_id,
            tool_name=invocation.name,
            status=ToolExecutionStatus.DENIED,
            error_code="TOOL_LIMIT_EXCEEDED",
            error_message="Tool call limit exceeded.",
            duration_ms=0,
        )
        definition = self.registry.get(invocation.name)
        self._record(
            str(uuid4()),
            context,
            invocation.name,
            definition.spec.risk.value if definition else "UNKNOWN",
            result,
            started,
            False,
            "not_required",
            _input_metadata(invocation.arguments),
        )
        return result

    def _record(
        self,
        execution_id: str,
        context: ToolExecutionContext,
        tool_name: str,
        risk: str,
        result: ToolResult,
        started: datetime,
        approval_required: bool,
        approval_state: str,
        input_metadata: dict[str, Any],
    ) -> None:
        finished = datetime.now(UTC)
        self.audit.record(
            {
                "tool_execution_id": execution_id,
                "request_id": context.request_id,
                "tool_call_id": context.tool_call_id,
                "tool_name": tool_name,
                "workspace_id": context.workspace.workspace_id if context.workspace else None,
                "risk": risk,
                "status": result.status.value,
                "started_at": started.isoformat(),
                "finished_at": finished.isoformat(),
                "duration_ms": result.duration_ms,
                "approval_required": approval_required,
                "approval_state": approval_state,
                "error_code": result.error_code,
                "input_metadata": input_metadata,
                "result_metadata": _result_metadata(result),
            }
        )


def _elapsed(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _input_metadata(arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "field_count": len(arguments),
        "fields": {key: type(value).__name__ for key, value in sorted(arguments.items())},
    }


def _result_metadata(result: ToolResult) -> dict[str, Any]:
    return {
        "content_keys": sorted(result.content.keys()),
        "truncated": result.truncated,
        "original_chars": result.original_chars,
        "returned_chars": result.returned_chars,
    }


def _validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    return [
        {"loc": list(error["loc"]), "type": error["type"]}
        for error in exc.errors(include_input=False)
    ]


def _bounded_content(
    content: dict[str, Any],
    max_chars: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    encoded = json.dumps(content, sort_keys=True, default=str)
    if len(encoded) <= max_chars:
        return content, {
            "truncated": False,
            "original_chars": len(encoded),
            "returned_chars": len(encoded),
        }
    truncated = encoded[:max_chars]
    return {
        "truncated_json_prefix": truncated,
        "truncation": {
            "truncated": True,
            "original_chars": len(encoded),
            "returned_chars": len(truncated),
        },
    }, {
        "truncated": True,
        "original_chars": len(encoded),
        "returned_chars": len(truncated),
    }
