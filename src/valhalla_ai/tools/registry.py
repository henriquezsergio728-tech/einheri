from __future__ import annotations

from valhalla_ai.tools.models import ToolDefinition, ToolSpec


class ToolRegistryError(ValueError):
    pass


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        name = definition.spec.name
        if name in self._tools:
            raise ToolRegistryError(f"tool already registered: {name}")
        self._tools[name] = definition

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def require(self, name: str) -> ToolDefinition:
        item = self.get(name)
        if item is None:
            raise ToolRegistryError(f"unknown tool: {name}")
        return item

    def list(self) -> list[ToolSpec]:
        return [self._tools[name].spec for name in sorted(self._tools)]
