# Safe MCP Tool Example

This standalone MCP server exposes harmless read-only tools. It uses the MCP and AnyIO
runtime already installed with the normal Einheri wheel.

Configure it with Einheri:

```bash
ein mcp add demo-add \
  --command python \
  --arg /absolute/path/to/examples/mcp-tool/server.py \
  --cwd /absolute/path/to/examples/mcp-tool
ein mcp refresh demo-add
ein mcp tools demo-add
ein mcp allow-tool demo-add add
ein mcp enable demo-add
```

`MCP IMPORT != AUTHORITY`: discovery alone does not allow tool use. The operator must grant
the specific tool through Einheri host policy.
