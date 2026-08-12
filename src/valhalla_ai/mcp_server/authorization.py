from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

from valhalla_ai.mcp_server.auth import McpClientIdentity
from valhalla_ai.mcp_server.exports import export_eligibility
from valhalla_ai.storage.mcp_server import (
    McpServerExportRepository,
    McpServerGrantRecord,
    McpServerGrantRepository,
    McpServerPrincipalRecord,
    McpServerPrincipalRepository,
)
from valhalla_ai.storage.tools import ToolExecutionRepository
from valhalla_ai.tools.models import ToolDefinition
from valhalla_ai.tools.registry import ToolRegistry


class McpClientAuthorizationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(code)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class EffectiveGrant:
    tool_name: str
    state: str
    schema_hash: str | None
    grant: McpServerGrantRecord | None
    definition: ToolDefinition | None


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    reason: str
    principal: McpServerPrincipalRecord | None
    grant: McpServerGrantRecord | None


class McpClientAuthorizationService:
    def __init__(
        self,
        principal_repo: McpServerPrincipalRepository,
        grant_repo: McpServerGrantRepository,
        export_repo: McpServerExportRepository,
        audit: ToolExecutionRepository,
        registry: ToolRegistry,
    ) -> None:
        self.principal_repo = principal_repo
        self.grant_repo = grant_repo
        self.export_repo = export_repo
        self.audit = audit
        self.registry = registry

    def create_client(
        self,
        *,
        alias: str,
        issuer: str,
        client_id: str,
        match_mode: str = "CLIENT",
        subject_hash: str | None = None,
    ) -> McpServerPrincipalRecord:
        if match_mode not in {"CLIENT", "SUBJECT"}:
            raise McpClientAuthorizationError("MCP_CLIENT_MATCH_MODE_INVALID", "invalid mode")
        if match_mode == "CLIENT" and subject_hash is not None:
            raise McpClientAuthorizationError(
                "MCP_CLIENT_SUBJECT_NOT_ALLOWED", "subject not allowed"
            )
        if match_mode == "SUBJECT" and not subject_hash:
            raise McpClientAuthorizationError("MCP_CLIENT_SUBJECT_REQUIRED", "subject required")
        return self.principal_repo.create(
            alias=alias,
            issuer=issuer.rstrip("/"),
            client_id=client_id,
            match_mode=match_mode,
            subject_hash=subject_hash,
        )

    def grant_tool(
        self, alias: str, tool_name: str, expires_at: str | None = None
    ) -> EffectiveGrant:
        principal = self._require_principal(alias)
        definition = self.registry.get(tool_name)
        if definition is None:
            raise McpClientAuthorizationError("MCP_GRANT_TOOL_NOT_ELIGIBLE", "tool missing")
        exported = set(self.export_repo.enabled_tool_names())
        if tool_name not in exported:
            raise McpClientAuthorizationError("MCP_GRANT_TOOL_NOT_EXPORTED", "tool not exported")
        eligible, _reason = export_eligibility(definition.spec)
        if not eligible:
            raise McpClientAuthorizationError("MCP_GRANT_TOOL_NOT_ELIGIBLE", "tool not eligible")
        grant = self.grant_repo.set_grant(
            principal_id=principal.principal_id,
            tool_name=tool_name,
            approved_schema_hash=schema_hash(definition),
            expires_at=expires_at,
        )
        return self._grant_state(principal, grant)

    def revoke_tool(self, alias: str, tool_name: str) -> EffectiveGrant:
        principal = self._require_principal(alias)
        grant = self.grant_repo.set_enabled(principal.principal_id, tool_name, False)
        return self._grant_state(principal, grant)

    def list_grants(self, alias: str) -> list[EffectiveGrant]:
        principal = self._require_principal(alias)
        return [
            self._grant_state(principal, grant)
            for grant in self.grant_repo.list_for_principal(principal.principal_id)
        ]

    def effective_definitions(self, identity: McpClientIdentity | None) -> list[ToolDefinition]:
        principal = self.resolve_principal(identity)
        if principal is None or not principal.enabled:
            return []
        states = [
            self._grant_state(principal, grant)
            for grant in self.grant_repo.enabled_for_principal(principal.principal_id)
        ]
        return [
            state.definition
            for state in states
            if state.state == "ACTIVE" and state.definition is not None
        ]

    def authorize(
        self, identity: McpClientIdentity | None, tool_name: str
    ) -> AuthorizationDecision:
        principal = self.resolve_principal(identity)
        if principal is None:
            return AuthorizationDecision(False, "CLIENT_NOT_FOUND", None, None)
        if not principal.enabled:
            return AuthorizationDecision(False, "CLIENT_DISABLED", principal, None)
        grants = {
            grant.tool_name: grant
            for grant in self.grant_repo.enabled_for_principal(principal.principal_id)
        }
        grant = grants.get(tool_name)
        if grant is None:
            return AuthorizationDecision(False, "TOOL_NOT_GRANTED", principal, None)
        state = self._grant_state(principal, grant)
        if state.state != "ACTIVE":
            return AuthorizationDecision(False, state.state, principal, grant)
        return AuthorizationDecision(True, "ALLOWED", principal, grant)

    def resolve_principal(
        self, identity: McpClientIdentity | None
    ) -> McpServerPrincipalRecord | None:
        if identity is None or not identity.client_id:
            return None
        return self.principal_repo.resolve(
            identity.issuer.rstrip("/"),
            identity.client_id,
            identity.subject_hash,
        )

    def audit_denial(
        self,
        *,
        identity: McpClientIdentity | None,
        decision: AuthorizationDecision,
        tool_name: str,
        transport: str,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        client_identity = identity.audit_metadata() if identity else {}
        self.audit.record(
            {
                "tool_execution_id": str(uuid4()),
                "request_id": f"mcp-denied-{uuid4()}",
                "tool_call_id": f"mcp-denied-{uuid4()}",
                "tool_name": tool_name,
                "workspace_id": None,
                "risk": "UNKNOWN",
                "status": "denied",
                "started_at": now,
                "finished_at": now,
                "duration_ms": 0,
                "approval_required": False,
                "approval_state": "not_required",
                "error_code": "MCP_CLIENT_TOOL_NOT_GRANTED",
                "input_metadata": {
                    "caller": "mcp_server",
                    "transport": transport,
                    "authenticated": identity is not None,
                    "authorization_outcome": "denied",
                    "authorization_reason": decision.reason,
                    "principal_id": decision.principal.principal_id if decision.principal else None,
                    "client_alias": decision.principal.alias if decision.principal else None,
                    "client_identity": client_identity,
                },
                "result_metadata": {},
            }
        )

    def _grant_state(
        self,
        principal: McpServerPrincipalRecord,
        grant: McpServerGrantRecord,
    ) -> EffectiveGrant:
        definition = self.registry.get(grant.tool_name)
        current_hash = schema_hash(definition) if definition else None
        if not principal.enabled:
            state = "CLIENT_DISABLED"
        elif not grant.enabled:
            state = "DISABLED"
        elif definition is None:
            state = "TOOL_MISSING"
        elif grant.tool_name not in set(self.export_repo.enabled_tool_names()):
            state = "NOT_EXPORTED"
        elif current_hash != grant.approved_schema_hash:
            state = "SCHEMA_CHANGED"
        elif grant.expires_at and datetime.fromisoformat(grant.expires_at) <= datetime.now(UTC):
            state = "EXPIRED"
        else:
            eligible, _reason = export_eligibility(definition.spec)
            state = "ACTIVE" if eligible else "TOOL_MISSING"
        return EffectiveGrant(
            tool_name=grant.tool_name,
            state=state,
            schema_hash=current_hash,
            grant=grant,
            definition=definition,
        )

    def _require_principal(self, alias: str) -> McpServerPrincipalRecord:
        principal = self.principal_repo.get_by_alias(alias)
        if principal is None:
            raise McpClientAuthorizationError("MCP_CLIENT_NOT_FOUND", "client not found")
        return principal


def schema_hash(definition: ToolDefinition) -> str:
    raw = json.dumps(
        definition.spec.input_schema,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
