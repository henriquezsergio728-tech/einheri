from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from valhalla_ai.orchestration.service import OrchestrationService

router = APIRouter(prefix="/v1/tools")


async def get_tool_service_dependency() -> OrchestrationService:
    raise RuntimeError("tool service dependency was not configured")


@router.get("")
async def list_tools(
    service: Annotated[OrchestrationService, Depends(get_tool_service_dependency)],
) -> list[dict[str, Any]]:
    if service.tool_executor is None:
        return []
    return [spec.model_dump() for spec in service.tool_executor.registry.list()]
