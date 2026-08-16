# Concurrency And Backpressure

Einheri uses conservative local-process limits for CPU-backed model work.

Configured limits:

- `operations.max_concurrent_model_requests`
- `operations.model_backpressure_timeout_seconds`
- `operations.max_concurrent_tool_requests`
- `operations.max_concurrent_mcp_calls`

Local model generation acquires a model permit before calling the provider. If capacity is
not available before the bounded wait expires, the request fails with structured
`BACKPRESSURE` rather than queueing indefinitely.

Streaming requests hold capacity only while provider generation is active. Downstream
disconnects use async generator cleanup to release capacity.

Tool execution is separately bounded. Mutating tools continue to require exact approval,
preconditions, and single-use consumption.
