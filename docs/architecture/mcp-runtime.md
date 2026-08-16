# MCP Runtime

Outbound MCP tools remain an interoperability boundary, not an authorization boundary.
Imported MCP descriptors and results are untrusted until Einheri configuration, allowlist,
schema, and tool policy accept them.

Current runtime behavior:

- persistent MCP configuration controls which discovered tools are importable
- disabled servers and blocked/schema-changed tools are not imported
- every MCP invocation is still authorized by Einheri tool policy
- MCP result text is returned as untrusted tool data
- persistent stdio sessions are owned by a process-lifetime `McpSessionManager`
- current server config and tool policy are reloaded before each reused MCP call
- transport sessions reconnect when the server transport fingerprint changes

MCP SDK lifecycle inspection:

- `stdio_client` owns subprocess creation, stdin/stdout memory streams, stream reader/writer
  tasks, and subprocess shutdown.
- `Client.__aenter__` enters the stdio transport, creates a `ClientSession`, negotiates the
  handshake, and stores the resulting exit stack for later cleanup.
- `Client.__aexit__` unwinds that stack. The stdio transport shields shutdown while it closes
  streams, stops the subprocess, and cancels its task group.
- Long-lived client sessions are supported by the SDK, but the `Client`/stdio transport must
  be closed by the async lifecycle that owns it.

The earlier Phase 6D reuse attempt failed because persistent clients were captured inside
global imported tool closures and then cleaned up from pytest/global teardown rather than the
owning async lifecycle. That made cleanup cross-loop and left shielded SDK shutdown vulnerable
to hangs. The current design keeps reusable MCP transports behind one lifecycle-owned manager:
FastAPI lifespan creates it, imported tools receive only the manager reference, and lifespan
shutdown closes all sessions before provider shutdown. Tests that open reusable sessions close
the manager inside the same async test.
