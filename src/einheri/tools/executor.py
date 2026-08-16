from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from einheri.storage.tools import ToolApprovalRepository, ToolExecutionRepository
from einheri.tools.models import (
    ApprovalState,
    MutationPreview,
    ToolExecutionContext,
    ToolExecutionStatus,
    ToolInvocation,
    ToolPolicyReason,
    ToolPolicyStatus,
    ToolResult,
    ToolRisk,
)
from einheri.tools.mutations import MutationPreconditionError, invocation_hash
from einheri.tools.policy import ToolPolicy
from einheri.tools.registry import ToolRegistry

ApprovalHandler = Any


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        policy: ToolPolicy,
        audit: ToolExecutionRepository,
        approvals: ToolApprovalRepository | None = None,
        *,
        timeout_seconds: float,
        result_max_chars: int,
        approval_ttl_seconds: int = 300,
        max_concurrent_calls: int | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy
        self.audit = audit
        self.approvals = approvals
        self.timeout_seconds = timeout_seconds
        self.result_max_chars = result_max_chars
        self.approval_ttl_seconds = approval_ttl_seconds
        self._semaphore = (
            asyncio.BoundedSemaphore(max_concurrent_calls) if max_concurrent_calls else None
        )

    async def execute(
        self,
        invocation: ToolInvocation,
        context: ToolExecutionContext,
        *,
        tools_enabled: bool,
        allow_mutations: bool = False,
        approval_handler: ApprovalHandler | None = None,
    ) -> ToolResult:
        started = datetime.now(UTC)
        started_perf = time.perf_counter()
        execution_id = str(uuid4())
        definition = self.registry.get(invocation.name)
        spec = definition.spec if definition else None
        decision = self.policy.authorize(
            spec,
            context,
            tools_enabled=tools_enabled,
            allow_mutations=allow_mutations,
        )
        input_metadata = _input_metadata(invocation.arguments) | _context_metadata(context)
        if decision.status == ToolPolicyStatus.DENIED:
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

        if definition.spec.risk == ToolRisk.MUTATING:
            return await self._execute_mutating(
                definition,
                parsed,
                invocation,
                context,
                started,
                started_perf,
                input_metadata,
                approval_handler,
            )

        try:
            if self._semaphore is None:
                content = await asyncio.wait_for(
                    definition.handler(parsed, context),
                    timeout=self.timeout_seconds,
                )
            else:
                async with self._semaphore:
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
        except Exception as exc:
            error_code = getattr(exc, "code", "TOOL_EXECUTION_FAILED")
            is_denied = str(error_code).startswith("MCP_") and error_code not in {
                "MCP_PROCESS_FAILED",
                "MCP_TIMEOUT",
                "MCP_EXECUTABLE_NOT_FOUND",
            }
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.DENIED if is_denied else ToolExecutionStatus.FAILED,
                error_code=error_code,
                error_message=getattr(exc, "message", "Tool execution failed."),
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
            _input_metadata(invocation.arguments) | _context_metadata(context),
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

    async def _execute_mutating(
        self,
        definition,
        parsed,
        invocation: ToolInvocation,
        context: ToolExecutionContext,
        started: datetime,
        started_perf: float,
        input_metadata: dict[str, Any],
        approval_handler: ApprovalHandler | None,
    ) -> ToolResult:
        execution_id = str(uuid4())
        if definition.preview_handler is None or definition.apply_handler is None:
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.DENIED,
                error_code=ToolPolicyReason.TOOL_RISK_NOT_ALLOWED.value,
                error_message="Mutating tool is not executable.",
                duration_ms=_elapsed(started_perf),
            )
            self._record(
                execution_id,
                context,
                invocation.name,
                definition.spec.risk.value,
                result,
                started,
                True,
                "missing_preview",
                input_metadata,
            )
            return result
        try:
            preview = await asyncio.wait_for(
                definition.preview_handler(parsed, context),
                timeout=self.timeout_seconds,
            )
        except Exception:
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.FAILED,
                error_code="MUTATION_PREVIEW_FAILED",
                error_message="Mutation preview failed.",
                duration_ms=_elapsed(started_perf),
            )
            self._record(
                execution_id,
                context,
                invocation.name,
                definition.spec.risk.value,
                result,
                started,
                True,
                ApprovalState.INVALIDATED.value,
                input_metadata,
            )
            return result
        approval_id = str(uuid4())
        self._record_approval(approval_id, context, invocation, definition.spec.risk.value, preview)
        approved = False
        if approval_handler is not None:
            approved = bool(await approval_handler(preview, approval_id))
        if not approved:
            if self.approvals is not None:
                self.approvals.set_state(
                    approval_id,
                    ApprovalState.DENIED.value,
                    field="decided_at",
                )
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.DENIED,
                content=_preview_metadata(preview),
                error_code=ToolPolicyReason.TOOL_APPROVAL_REQUIRED.value,
                error_message="Mutation approval required.",
                duration_ms=_elapsed(started_perf),
                approval_id=approval_id,
            )
            self._record(
                execution_id,
                context,
                invocation.name,
                definition.spec.risk.value,
                result,
                started,
                True,
                ApprovalState.DENIED.value,
                input_metadata,
            )
            return result
        if self.approvals is not None:
            record = self.approvals.get(approval_id)
            if record is None or record["state"] == ApprovalState.CONSUMED.value:
                return self._approval_error(
                    invocation,
                    context,
                    definition.spec.risk.value,
                    started,
                    started_perf,
                    input_metadata,
                    "APPROVAL_ALREADY_CONSUMED",
                    approval_id,
                )
            if _expired(record):
                self.approvals.set_state(
                    approval_id,
                    ApprovalState.EXPIRED.value,
                    field="decided_at",
                )
                return self._approval_error(
                    invocation,
                    context,
                    definition.spec.risk.value,
                    started,
                    started_perf,
                    input_metadata,
                    "APPROVAL_EXPIRED",
                    approval_id,
                )
            approved_transition = self.approvals.transition_state(
                approval_id,
                from_states={ApprovalState.PENDING.value},
                to_state=ApprovalState.APPROVED.value,
                field="decided_at",
            )
            if not approved_transition:
                return self._approval_error(
                    invocation,
                    context,
                    definition.spec.risk.value,
                    started,
                    started_perf,
                    input_metadata,
                    "APPROVAL_ALREADY_CONSUMED",
                    approval_id,
                )
        try:
            content = await asyncio.wait_for(
                definition.apply_handler(parsed, context, preview),
                timeout=self.timeout_seconds,
            )
            if self.approvals is not None:
                self.approvals.transition_state(
                    approval_id,
                    from_states={ApprovalState.APPROVED.value},
                    to_state=ApprovalState.CONSUMED.value,
                    field="consumed_at",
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
                approval_id=approval_id,
            )
        except MutationPreconditionError:
            if self.approvals is not None:
                self.approvals.set_state(
                    approval_id,
                    ApprovalState.INVALIDATED.value,
                    field="consumed_at",
                )
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.FAILED,
                error_code=ToolPolicyReason.MUTATION_PRECONDITION_FAILED.value,
                error_message="Mutation precondition failed.",
                duration_ms=_elapsed(started_perf),
                approval_id=approval_id,
            )
        except Exception:
            if self.approvals is not None:
                self.approvals.set_state(
                    approval_id,
                    ApprovalState.INVALIDATED.value,
                    field="consumed_at",
                )
            result = ToolResult(
                tool_call_id=invocation.tool_call_id,
                tool_name=invocation.name,
                status=ToolExecutionStatus.FAILED,
                error_code="TOOL_EXECUTION_FAILED",
                error_message="Tool execution failed.",
                duration_ms=_elapsed(started_perf),
                approval_id=approval_id,
            )
        self._record(
            execution_id,
            context,
            invocation.name,
            definition.spec.risk.value,
            result,
            started,
            True,
            self.approvals.get(approval_id)["state"] if self.approvals else "approved",
            input_metadata,
        )
        return result

    def _record_approval(
        self,
        approval_id: str,
        context: ToolExecutionContext,
        invocation: ToolInvocation,
        risk: str,
        preview: MutationPreview,
    ) -> None:
        if self.approvals is None:
            return
        created = datetime.now(UTC)
        expires = created.timestamp() + self.approval_ttl_seconds
        self.approvals.create(
            {
                "approval_id": approval_id,
                "request_id": context.request_id,
                "tool_call_id": context.tool_call_id,
                "workspace_id": context.workspace.workspace_id if context.workspace else None,
                "tool_name": invocation.name,
                "risk": risk,
                "invocation_hash": preview.invocation_hash,
                "preview_hash": preview.preview_hash,
                "precondition_hash": preview.precondition_hash,
                "state": ApprovalState.PENDING.value,
                "created_at": created.isoformat(),
                "expires_at": datetime.fromtimestamp(expires, UTC).isoformat(),
                "metadata": {
                    "path": preview.path,
                    "before_sha256": preview.before_sha256,
                    "after_sha256": preview.after_sha256,
                    "added_lines": preview.added_lines,
                    "removed_lines": preview.removed_lines,
                    "operation_count": preview.metadata.get("operation_count"),
                    "argument_hash": invocation_hash(invocation.name, invocation.arguments),
                },
            }
        )

    def _approval_error(
        self,
        invocation: ToolInvocation,
        context: ToolExecutionContext,
        risk: str,
        started: datetime,
        started_perf: float,
        input_metadata: dict[str, Any],
        code: str,
        approval_id: str,
    ) -> ToolResult:
        result = ToolResult(
            tool_call_id=invocation.tool_call_id,
            tool_name=invocation.name,
            status=ToolExecutionStatus.DENIED,
            error_code=code,
            error_message=code,
            duration_ms=_elapsed(started_perf),
            approval_id=approval_id,
        )
        self._record(
            str(uuid4()),
            context,
            invocation.name,
            risk,
            result,
            started,
            True,
            code,
            input_metadata,
        )
        return result


def _elapsed(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _input_metadata(arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "field_count": len(arguments),
        "fields": {key: type(value).__name__ for key, value in sorted(arguments.items())},
    }


def _context_metadata(context: ToolExecutionContext) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "caller": context.caller,
        "transport": context.transport,
        "authenticated": context.authenticated,
    }
    if context.client_identity:
        metadata["client_identity"] = context.client_identity
    if context.authorization:
        metadata["authorization"] = context.authorization
    return metadata


def _result_metadata(result: ToolResult) -> dict[str, Any]:
    return {
        "content_keys": sorted(result.content.keys()),
        "truncated": result.truncated,
        "original_chars": result.original_chars,
        "returned_chars": result.returned_chars,
        "approval_id": result.approval_id,
    }


def _preview_metadata(preview: MutationPreview) -> dict[str, Any]:
    return {
        "approval_required": True,
        "path": preview.path,
        "before_sha256": preview.before_sha256,
        "after_sha256": preview.after_sha256,
        "preview_hash": preview.preview_hash,
        "precondition_hash": preview.precondition_hash,
        "added_lines": preview.added_lines,
        "removed_lines": preview.removed_lines,
        "diff": preview.diff,
        "metadata": preview.metadata,
    }


def _expired(record: dict[str, Any]) -> bool:
    expires_at = datetime.fromisoformat(record["expires_at"])
    return datetime.now(UTC) >= expires_at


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
