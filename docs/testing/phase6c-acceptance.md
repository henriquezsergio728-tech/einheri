# Phase 6C Acceptance

Phase 6C adds responsive interaction and small compatibility surfaces.

Baseline before work:

- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q`: 228 passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .`: passed

Valhalla start snapshot:

```text
f231f967a5a1b4b61fb718bbbccfc0af7aa84644
 M services/ai/src/valhalla_ai/api/errors.py
 M services/ai/src/valhalla_ai/api/schemas.py
 M services/ai/src/valhalla_ai/config.py
 M services/ai/src/valhalla_ai/main.py
 M services/ai/src/valhalla_ai/orchestration/service.py
?? services/ai/src/valhalla_ai/context/
?? services/ai/src/valhalla_ai/orchestration/platform_context.py
?? services/ai/tests/api/test_platform_grounding.py
?? services/ai/tests/unit/test_context_sources.py
```

Representative acceptance areas:

- provider stream event ordering
- stream and non-stream final content equivalence
- native SSE events
- OpenAI-compatible non-streaming response shape
- OpenAI-compatible streaming chunks and `[DONE]`
- unsupported compatibility field errors
- Python SDK health, ready, models, chat, and chat_stream
- stale knowledge streaming rejection before provider generation
- trust regression through existing tool/MCP/cloud tests

Live acceptance should use:

```bash
export XDG_CONFIG_HOME=/tmp/einheri-6c/config
export XDG_DATA_HOME=/tmp/einheri-6c/data
export XDG_CACHE_HOME=/tmp/einheri-6c/cache
export UV_CACHE_DIR=/tmp/einheri-uv-cache
```

Then start:

```bash
uv run ein serve --host 127.0.0.1 --port 8090
```

Native streaming:

```bash
curl -N http://127.0.0.1:8090/v1/chat/stream \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in three short parts."}]}'
```

OpenAI-compatible subset:

```bash
curl -N http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local-fast","stream":true,"messages":[{"role":"user","content":"Say hello."}]}'
```

Final verification:

- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .`: passed, 113 files
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q`: 233 passed
- native `/v1/chat/stream` SSE emitted started, delta, completed
- OpenAI-compatible `/v1/chat/completions` streaming emitted chunks and `[DONE]`
- OpenAI-compatible non-streaming returned `chat.completion`
- unsupported compatibility `tools` field returned `unsupported_field`
- `EinheriClient.chat_stream(...)` returned the streamed final text
- CLI `ein ask ...` streamed text while diagnostics stayed on stderr
- temp workspace `/tmp/einheri-6c-workspace` indexed one document/one chunk as fresh
- grounded CLI streaming surfaced `knowledge: 1/1 evidence` and returned `FREKI-731`
- disconnect smoke closed a native SSE client after first `response.delta`; server stayed `ready`

Valhalla end snapshot:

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
```
