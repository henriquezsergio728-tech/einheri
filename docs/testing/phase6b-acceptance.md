# Phase 6B Acceptance

Phase 6B adds standalone runtime and lifecycle contracts on top of the completed Phase 6A
host-independence checkpoint.

Validated contract areas:

- `ein --version` reports the package identity used by FastAPI metadata.
- `ein serve` is the foreground native API command and defaults to loopback.
- Non-loopback native API binds are rejected for Phase 6B.
- Startup initializes standalone XDG directories and SQLite state.
- `/health` is provider-free liveness with Einheri identity.
- `/ready` reports database writability, provider/model state, and degraded provider-down
  startup without blocking process boot.
- Knowledge freshness detects add, modify, and delete transitions without embedding calls.
- Refresh uses incremental indexing and leaves failed refreshes stale.
- Grounded workspace ask refuses stale knowledge with an explicit refresh action.

Representative local acceptance commands:

```bash
UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q
```

Fresh-state manual runtime exercise:

```bash
export XDG_CONFIG_HOME=/tmp/einheri-6b/config
export XDG_DATA_HOME=/tmp/einheri-6b/data
export XDG_CACHE_HOME=/tmp/einheri-6b/cache
uv run ein --version
uv run ein status
uv run ein doctor
uv run ein serve --host 127.0.0.1 --port 8090
```

In a second terminal:

```bash
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/ready
curl -s http://127.0.0.1:8090/v1/models
```
