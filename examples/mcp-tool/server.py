from __future__ import annotations

import anyio
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("einheri-example-tools")


@mcp.tool(description="Add two integers. Read-only and deterministic.")
def add(a: int, b: int) -> str:
    return str(a + b)


@mcp.tool(description="Echo text with an example prefix. Read-only and deterministic.")
def echo(text: str) -> str:
    return f"echo: {text}"


@mcp.tool(description="Return a short project summary string.")
def project_summary() -> str:
    return "This example MCP server exposes deterministic read-only tools for Einheri."


def main() -> None:
    anyio.run(mcp.run_stdio_async)


if __name__ == "__main__":
    main()
