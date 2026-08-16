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

Remaining blocker:

- persistent outbound MCP stdio session reuse is not enabled because bounded SDK teardown
  could not be proven without hanging local tests.

Final verification:

- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .`: passed, 118 files
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q`: 237 passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run python -m compileall -q src`: passed
- `git diff --check`: passed
- active Valhalla runtime residue search: zero matches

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
