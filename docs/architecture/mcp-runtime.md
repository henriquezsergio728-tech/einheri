# MCP Runtime

Outbound MCP tools remain an interoperability boundary, not an authorization boundary.
Imported MCP descriptors and results are untrusted until Einheri configuration, allowlist,
schema, and tool policy accept them.

Current runtime behavior:

- persistent MCP configuration controls which discovered tools are importable
- disabled servers and blocked/schema-changed tools are not imported
- every MCP invocation is still authorized by Einheri tool policy
- MCP result text is returned as untrusted tool data

Persistent stdio session reuse is a Phase 6D target, but it is not enabled in this
checkpoint. The available MCP SDK shutdown path shields teardown work, and holding a
session open across requests was not bounded cleanly in local acceptance. Einheri therefore
keeps one-call stdio sessions until a bounded reusable transport can be implemented without
orphan subprocess risk.
