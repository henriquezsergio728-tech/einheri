# MCP Integration

Einheri can import local stdio MCP tools and can expose selected Einheri tools through its
inbound MCP server.

MCP import is not authority. The operator still grants individual tool permission through
Einheri host policy.

## Beginner Example

Use the harmless read-only example at [examples/mcp-tool](../../examples/mcp-tool/).

Configure it:

```bash
ein mcp add demo-add \
  --command python \
  --arg /absolute/path/to/examples/mcp-tool/server.py \
  --cwd /absolute/path/to/examples/mcp-tool
```

Discover tools:

```bash
ein mcp refresh demo-add
ein mcp tools demo-add
```

Allow one read-only tool:

```bash
ein mcp allow-tool demo-add add
ein mcp enable demo-add
```

Invoke through Einheri after host policy allows it:

```bash
ein ask "Use the add MCP tool to add 2 and 3." --model local-fast --no-knowledge
```

## Authority Notes

- `MCP IMPORT != AUTHORITY`
- `MCP IMPORT != MCP RE-EXPORT`
- `GLOBAL EXPORT != CLIENT GRANT`
- read-only beginner examples should not mutate local files or external systems
