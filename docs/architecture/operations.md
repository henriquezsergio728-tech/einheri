# Operations

Operational surfaces stay cheap and privacy-safe.

`/metrics` exposes process-local counters and gauges only. It does not inspect workspaces,
call models, run tools, include prompt text, include request identifiers, or label by user
content, workspace path, JWT subject, tool arguments, or raw tool output.

Current metrics include:

- `einheri_info`
- `einheri_requests_total`
- `einheri_requests_in_flight`
- `einheri_model_concurrency_limit`
- `einheri_backpressure_rejections_total`

`ein perf status` reports configured model/tool/MCP limits, streaming support, and model
pass defaults without running inference.
