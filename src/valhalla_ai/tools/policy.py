from __future__ import annotations

from valhalla_ai.tools.models import (
    ToolExecutionContext,
    ToolPermission,
    ToolPolicyDecision,
    ToolPolicyReason,
    ToolPolicyStatus,
    ToolRisk,
    ToolSpec,
)


class ToolPolicy:
    def authorize(
        self,
        spec: ToolSpec | None,
        context: ToolExecutionContext,
        *,
        tools_enabled: bool,
        allow_mutations: bool = False,
    ) -> ToolPolicyDecision:
        if spec is None:
            return ToolPolicyDecision(
                status=ToolPolicyStatus.DENIED,
                reason=ToolPolicyReason.TOOL_NOT_FOUND,
            )
        if not tools_enabled or not spec.enabled:
            return ToolPolicyDecision(
                status=ToolPolicyStatus.DENIED,
                reason=ToolPolicyReason.TOOL_PERMISSION_DENIED,
            )
        if spec.workspace_required and context.workspace is None:
            return ToolPolicyDecision(
                status=ToolPolicyStatus.DENIED,
                reason=ToolPolicyReason.TOOL_WORKSPACE_REQUIRED,
            )
        if spec.risk != ToolRisk.READ_ONLY:
            if spec.risk == ToolRisk.MUTATING and allow_mutations:
                return ToolPolicyDecision(
                    status=ToolPolicyStatus.APPROVAL_REQUIRED,
                    reason=ToolPolicyReason.TOOL_APPROVAL_REQUIRED,
                    approval_required=True,
                    approval_state="pending",
                )
            return ToolPolicyDecision(
                status=ToolPolicyStatus.DENIED,
                reason=ToolPolicyReason.TOOL_RISK_NOT_ALLOWED,
            )
        if spec.approval == ToolPermission.DENIED:
            return ToolPolicyDecision(
                status=ToolPolicyStatus.DENIED,
                reason=ToolPolicyReason.TOOL_PERMISSION_DENIED,
            )
        return ToolPolicyDecision(
            status=ToolPolicyStatus.ALLOWED,
            reason=ToolPolicyReason.TOOL_ALLOWED,
        )
