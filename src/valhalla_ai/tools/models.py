from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from valhalla_ai.storage.workspace import Workspace


class ToolRisk(StrEnum):
    READ_ONLY = "READ_ONLY"
    MUTATING = "MUTATING"
    EXTERNAL = "EXTERNAL"
    PRIVILEGED = "PRIVILEGED"


class ToolPermission(StrEnum):
    AUTO = "auto"
    APPROVAL_REQUIRED = "approval_required"
    DENIED = "denied"


class ToolExecutionStatus(StrEnum):
    RECEIVED = "received"
    VALIDATED = "validated"
    DENIED = "denied"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMEOUT = "timeout"


class ToolPolicyStatus(StrEnum):
    ALLOWED = "allowed"
    DENIED = "denied"
    APPROVAL_REQUIRED = "approval_required"


class ToolPolicyReason(StrEnum):
    TOOL_ALLOWED = "TOOL_ALLOWED"
    TOOL_NOT_FOUND = "TOOL_NOT_FOUND"
    TOOL_SCHEMA_INVALID = "TOOL_SCHEMA_INVALID"
    TOOL_PERMISSION_DENIED = "TOOL_PERMISSION_DENIED"
    TOOL_WORKSPACE_REQUIRED = "TOOL_WORKSPACE_REQUIRED"
    TOOL_APPROVAL_REQUIRED = "TOOL_APPROVAL_REQUIRED"
    TOOL_RISK_NOT_ALLOWED = "TOOL_RISK_NOT_ALLOWED"
    TOOL_LIMIT_EXCEEDED = "TOOL_LIMIT_EXCEEDED"
    APPROVAL_DENIED = "APPROVAL_DENIED"
    APPROVAL_ALREADY_CONSUMED = "APPROVAL_ALREADY_CONSUMED"
    APPROVAL_EXPIRED = "APPROVAL_EXPIRED"
    MUTATION_PRECONDITION_FAILED = "MUTATION_PRECONDITION_FAILED"


class ToolSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    input_schema: dict[str, Any]
    risk: ToolRisk
    workspace_required: bool
    network_access: bool = False
    mutates: bool = False
    approval: ToolPermission = ToolPermission.AUTO
    enabled: bool = True
    backend: str = "native"
    origin: str | None = None


class ToolInvocation(BaseModel):
    tool_call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    request_id: str
    tool_call_id: str
    workspace: Workspace | None = None
    workspace_root: Path | None = None
    sensitivity: str
    execution_mode: str
    caller_cwd: Path | None = None
    allow_mutations: bool = False
    caller: str = "valhalla"
    transport: str = "internal"
    authenticated: bool = False
    client_identity: dict[str, Any] = Field(default_factory=dict)
    authorization: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    tool_call_id: str
    tool_name: str
    status: ToolExecutionStatus
    content: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    truncated: bool = False
    original_chars: int | None = None
    returned_chars: int | None = None
    duration_ms: int | None = None
    approval_id: str | None = None


class ToolPolicyDecision(BaseModel):
    status: ToolPolicyStatus
    reason: ToolPolicyReason
    approval_required: bool = False
    approval_state: str = "not_required"

    @property
    def allowed(self) -> bool:
        return self.status == ToolPolicyStatus.ALLOWED


ToolHandler = Callable[[BaseModel, ToolExecutionContext], Awaitable[dict[str, Any]]]
ToolPreviewHandler = Callable[[BaseModel, ToolExecutionContext], Awaitable["MutationPreview"]]
ToolApplyHandler = Callable[
    [BaseModel, ToolExecutionContext, "MutationPreview"],
    Awaitable[dict[str, Any]],
]


class ApprovalState(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    DENIED = "DENIED"
    EXPIRED = "EXPIRED"
    CONSUMED = "CONSUMED"
    INVALIDATED = "INVALIDATED"


class MutationPreview(BaseModel):
    preview_id: str
    tool_name: str
    workspace_id: str
    path: str
    before_sha256: str
    after_sha256: str
    invocation_hash: str
    preview_hash: str
    precondition_hash: str
    added_lines: int
    removed_lines: int
    diff: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    spec: ToolSpec
    input_model: type[BaseModel]
    handler: ToolHandler
    preview_handler: ToolPreviewHandler | None = None
    apply_handler: ToolApplyHandler | None = None
