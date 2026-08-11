from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from valhalla_ai.config import Settings
from valhalla_ai.providers.base import ChatProvider
from valhalla_ai.storage.workspace import Workspace, WorkspaceRepository
from valhalla_ai.tools.registry import ToolRegistry

CapabilityState = Literal["READY", "ENABLED", "DISABLED", "UNAVAILABLE", "NOT_IMPLEMENTED"]


class CapabilityItem(BaseModel):
    key: str
    name: str
    state: CapabilityState
    enabled: bool
    available: bool
    details: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class CapabilityReport(BaseModel):
    service: str = "Valhalla AI Mesh"
    profile: str
    workspace: dict[str, Any] | None = None
    capabilities: list[CapabilityItem]
    commands: list[str]


class CapabilityService:
    def __init__(
        self,
        settings: Settings,
        provider: ChatProvider,
        workspace_repo: WorkspaceRepository,
        tool_registry: ToolRegistry,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.workspace_repo = workspace_repo
        self.tool_registry = tool_registry

    async def report(self, workspace: Workspace | None) -> CapabilityReport:
        health = await self.provider.health()
        model_states = {model.name: model.available for model in health.models}
        local_fast = self.settings.models.lightweight
        local_general = self.settings.models.general
        embedding = self.settings.models.embedding
        workspace_status = self.workspace_repo.status(workspace.workspace_id) if workspace else None
        knowledge = workspace_status["knowledge"] if workspace_status else None
        indexed = bool(knowledge and knowledge["documents"] > 0 and knowledge["chunks"] > 0)
        tools = self.tool_registry.list()
        mutating_tools = [tool for tool in tools if tool.risk == "MUTATING"]
        capabilities = [
            CapabilityItem(
                key="local_inference",
                name="Local inference",
                state=(
                    "READY" if health.reachable and model_states.get(local_fast) else "UNAVAILABLE"
                ),
                enabled=True,
                available=health.reachable and bool(model_states.get(local_fast)),
                details={"model": local_fast},
                reason=None if health.reachable else "Ollama is unreachable.",
            ),
            CapabilityItem(
                key="general_inference",
                name="General inference",
                state=(
                    "READY"
                    if health.reachable and model_states.get(local_general)
                    else "UNAVAILABLE"
                ),
                enabled=True,
                available=health.reachable and bool(model_states.get(local_general)),
                details={"model": local_general},
            ),
            CapabilityItem(
                key="embeddings",
                name="Embeddings",
                state=(
                    "READY" if health.reachable and model_states.get(embedding) else "UNAVAILABLE"
                ),
                enabled=self.settings.knowledge.enabled,
                available=health.reachable and bool(model_states.get(embedding)),
                details={"model": embedding},
            ),
            CapabilityItem(
                key="workspace_awareness",
                name="Workspace awareness",
                state="READY" if workspace else "UNAVAILABLE",
                enabled=True,
                available=workspace is not None,
                details={"workspace": workspace.name if workspace else None},
                reason=None if workspace else "No registered workspace resolved from caller cwd.",
            ),
            CapabilityItem(
                key="knowledge_index",
                name="Knowledge index",
                state="READY" if indexed else "UNAVAILABLE",
                enabled=self.settings.knowledge.enabled,
                available=indexed,
                details={
                    "documents": knowledge["documents"] if knowledge else 0,
                    "chunks": knowledge["chunks"] if knowledge else 0,
                },
            ),
            CapabilityItem(
                key="grounded_answers",
                name="Grounded answers",
                state="READY" if indexed else "UNAVAILABLE",
                enabled=self.settings.knowledge.enabled,
                available=indexed,
                details={"requires": "workspace knowledge or explicit --knowledge"},
            ),
            CapabilityItem(
                key="controlled_tools",
                name="Controlled tools",
                state="ENABLED" if self.settings.tools.enabled else "DISABLED",
                enabled=self.settings.tools.enabled,
                available=self.settings.tools.enabled,
                details={
                    "read_only_tools": len([tool for tool in tools if tool.risk == "READ_ONLY"]),
                    "max_calls_per_request": self.settings.tools.max_calls_per_request,
                    "result_max_chars": self.settings.tools.result_max_chars,
                },
            ),
            CapabilityItem(
                key="cloud_escalation",
                name="Cloud escalation",
                state=(
                    "ENABLED"
                    if self.settings.profile == "hybrid" and self.settings.cloud.enabled
                    else "DISABLED"
                ),
                enabled=self.settings.profile == "hybrid" and self.settings.cloud.enabled,
                available=self.settings.profile == "hybrid" and self.settings.cloud.enabled,
                details={"profile": self.settings.profile},
            ),
            CapabilityItem(
                key="mutation",
                name="Mutation",
                state=(
                    "ENABLED"
                    if self.settings.tools.enabled and mutating_tools
                    else "NOT_IMPLEMENTED"
                    if not mutating_tools
                    else "DISABLED"
                ),
                enabled=self.settings.tools.enabled and bool(mutating_tools),
                available=self.settings.tools.enabled and bool(mutating_tools),
                details={
                    "approval": "required",
                    "mutating_tools": len(mutating_tools),
                },
            ),
            CapabilityItem(
                key="shell_execution",
                name="Shell execution",
                state="NOT_IMPLEMENTED",
                enabled=False,
                available=False,
            ),
            CapabilityItem(
                key="mcp",
                name="MCP",
                state="NOT_IMPLEMENTED",
                enabled=False,
                available=False,
            ),
        ]
        return CapabilityReport(
            profile=self.settings.profile,
            workspace=workspace_status["workspace"] if workspace_status else None,
            capabilities=capabilities,
            commands=[
                "val ai capabilities",
                "val ai doctor",
                "val ai inspect workspace",
                "val ai tools list",
                "val ai git status",
            ],
        )
