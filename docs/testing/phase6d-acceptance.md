# Phase 6D Acceptance

Baseline:

- HEAD: `05087be`
- tag: `einheri-phase6c`
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q`: 233 passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .`: passed

Valhalla start snapshot:

```text
f231f967a5a1b4b61fb718bbbccfc0af7aa84644
 M docs/architecture/valhalla-ai-phase5-final-architecture.md
 M docs/security/valhalla-ai-phase5-trust-invariants.md
 M services/ai/src/valhalla_ai/api/errors.py
 M services/ai/src/valhalla_ai/api/routes_chat.py
 M services/ai/src/valhalla_ai/api/schemas.py
 M services/ai/src/valhalla_ai/config.py
 M services/ai/src/valhalla_ai/main.py
 M services/ai/src/valhalla_ai/orchestration/service.py
 M services/ai/tests/unit/test_schemas.py
?? docs/architecture/valhalla-ai-phase6v-principal-bound-context.md
?? services/ai/src/valhalla_ai/api/auth.py
?? services/ai/src/valhalla_ai/context/
?? services/ai/src/valhalla_ai/orchestration/platform_context.py
?? services/ai/tests/api/test_platform_grounding.py
?? services/ai/tests/unit/test_api_auth.py
?? services/ai/tests/unit/test_context_sources.py
?? services/ai/tests/unit/test_observability_context.py
```

Implemented acceptance areas:

- required live Git status is executed when explicitly requested and authorized
- tool evidence is surfaced in chat responses
- deterministic tool result obligations preserve omitted result values
- model pass accounting is present in response timing
- local model concurrency is bounded
- backpressure returns structured `BACKPRESSURE`
- metrics are bounded and privacy-safe
- MCP policy/config behavior remains covered by existing gateway tests
- persistent outbound MCP stdio sessions reuse one lifecycle-owned manager
- reused MCP calls re-check current server enablement, schema state, risk, and tool allowlist
- MCP transport fingerprint changes close the old session and reconnect boundedly
- streaming cancellation explicitly closes upstream provider streams and releases model capacity

MCP SDK lifecycle root cause:

- `mcp.client.stdio.stdio_client` owns the child process and stream tasks.
- `mcp.Client` keeps an async exit stack for the active session and transport.
- stdio shutdown is shielded while it closes streams, stops the subprocess, and cancels its
  task group.
- Persistent MCP is therefore viable only when session ownership and cleanup stay in the same
  async lifecycle.
- The previous failed reuse attempt captured clients in global tool closures and cleaned them
  up from test/global teardown outside the owner loop, which was the root cause of teardown
  hangs.

Final verification:

- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .`: passed, 118 files
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q`: 243 passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run python -m compileall -q src`: passed
- `git diff --check`: passed
- active Valhalla runtime residue search: zero matches

Additional final-closure regressions:

- persistent MCP runtime reuse: one session creation, later call reused the session
- persistent MCP policy re-check: deny after import blocked the cached tool before reuse
- MCP config invalidation: env-ref transport fingerprint change reconnected once
- MCP disable/re-enable: disabled server blocked the live reused transport; re-enable reused
  cleanly
- MCP failure/reconnect: failed reconnect returned `MCP_PROCESS_FAILED`; later recovery
  created a new session and succeeded
- stream cancellation: downstream generator close closed upstream provider stream and released
  the bounded model permit

Live final-closure evidence:

- `add(1,2)`, `add(10,20)`, `add(37,58)` returned `3`, `30`, `95`
- reuse timings: 615 ms, 7 ms, 9 ms
- reuse metrics after those calls: creations `1`, reuses `2`, active sessions `1`
- conversational MCP add ran three times; each final answer and tool evidence preserved `95`
- policy denial after import returned `MCP_TOOL_NOT_ALLOWED`; re-allow succeeded without
  restarting Einheri
- config env-ref change moved from child pid `632454` to `632481` and incremented reconnects
- process failure returned `MCP_PROCESS_FAILED`; recovery succeeded with result `9`
- cancellation acceptance observed `BACKPRESSURE`, closed the stream, active requests returned
  to `0`, and the replacement request succeeded
- modest load: 10 native tool successes, 3 reused MCP calls, 3 stream completions, 1 expected
  backpressure rejection, 0 unexpected failures
- shutdown after live acceptance left no demo MCP child pids and active sessions `0`

Live mixed RAG + tool acceptance:

- `/tmp/einheri-6d-workspace` indexed one architecture document/chunk
- live `ein ask ... --tools` surfaced `knowledge: 1/1 evidence`
- `workspace.info`, `git.status`, and `knowledge.search` executed
- final answer reported dirty workspace state and cited the architecture rule

Valhalla end snapshot:

```text
20c5a388a1829de911d4aed28540fdc6daaba89a
```

End status was clean.
