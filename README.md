# Valhalla AI Mesh Phase 1

Valhalla AI Mesh Phase 1 is a local-first AI orchestration service. It exposes a FastAPI HTTP API and a `val-ai` CLI, routes requests between two local Ollama models, and records sanitized request telemetry in SQLite.

The orchestrator, routing policy, logging, telemetry, and interfaces are the product. Ollama models are replaceable local providers.

## Architecture

```text
CLI or HTTP client
        |
        v
FastAPI orchestrator
        |
        +-- request validation
        +-- offline policy enforcement
        +-- deterministic task classification
        +-- local model routing
        +-- Ollama provider abstraction
        +-- response normalization
        +-- SQLite telemetry
        |
        v
Ollama on localhost
  |-- qwen3:4b-instruct
  `-- qwen3:8b
```

## Phase 1 Boundaries

Implemented: local Ollama chat, deterministic routing, structured-output helper, FastAPI, CLI, SQLite telemetry, readiness checks, scripts, and offline mocked tests.

Deferred: paid providers, LiteLLM, cloud fallback, web search, RAG, vector databases, repository indexing, long-term memory, MCP, tool execution, shell/filesystem access, autonomous agents, Open WebUI, authentication, and multi-tenancy.

## Fedora Prerequisites

- Python 3.12 or newer
- `uv` recommended for local Python execution
- `curl`
- Ollama installed locally

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama
sudo systemctl status ollama
```

If the user service is unavailable, run:

```bash
ollama serve
```

Check local Ollama:

```bash
make ai-check
```

## Pull Models

Model downloads are explicit and never happen during application startup or chat.

```bash
make ai-pull-models
```

This pulls:

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen3:8b
```

Override names when needed:

```bash
VALHALLA_AI_LIGHT_MODEL=qwen3:4b-instruct VALHALLA_AI_GENERAL_MODEL=qwen3:8b make ai-pull-models
```

After readiness and chat validation pass with `qwen3:4b-instruct`, remove the old
hybrid lightweight model to recover disk space:

```bash
ollama rm qwen3:4b
```

Do not remove `qwen3:4b-instruct` or `qwen3:8b`.

`qwen3:8b` can be significantly slower and more memory-intensive than
`qwen3:4b-instruct` on a 16 GB CPU-first Fedora machine. No GPU acceleration is configured
or assumed.

## Install Python Dependencies

From this directory:

```bash
uv sync --extra dev
```

## Start The API

Native Fedora development:

```bash
cd services/ai
uv run uvicorn valhalla_ai.main:app --host 127.0.0.1 --port 8090
```

The API binds to localhost by default.

Optional Compose profile:

```bash
docker compose --profile ai up ai
```

When running in a container, `127.0.0.1` inside the container is not the host. Configure `VALHALLA_AI_OLLAMA_URL`, for example `http://host.docker.internal:11434` if your container runtime supports it.

## CLI Usage

From `services/ai`:

```bash
uv run val-ai status
uv run val-ai models
uv run val-ai route "Review this event sourcing architecture"
uv run val-ai ask "Explain CAP theorem" --task-type explanation
uv run val-ai ask "Explain CAP theorem" --json
uv run val-ai history --limit 20
uv run val-ai doctor
```

From the repository root:

```bash
./val ai status
./val ai ask "Explain CAP theorem"
```

The CLI uses shared orchestration services directly, so routing logic is not duplicated.

## Offline Mode

The only supported Phase 1 profile is `offline`.

`config/offline.yaml` enforces:

- no remote providers
- no web access
- Ollama URL must point to localhost or a local container-host alias
- no automatic model pulls during runtime

After models are downloaded, inference works with internet access disabled.

Environment overrides:

```text
VALHALLA_AI_HOST
VALHALLA_AI_PORT
VALHALLA_AI_PROFILE
VALHALLA_AI_OLLAMA_URL
VALHALLA_AI_LIGHT_MODEL
VALHALLA_AI_GENERAL_MODEL
VALHALLA_AI_DATABASE_PATH
VALHALLA_AI_REQUEST_TIMEOUT
VALHALLA_AI_LOG_LEVEL
```

## API Examples

Health does not require Ollama:

```bash
curl http://127.0.0.1:8090/health
```

Readiness checks config, SQLite, Ollama reachability, and both models:

```bash
curl http://127.0.0.1:8090/ready
```

List logical aliases:

```bash
curl http://127.0.0.1:8090/v1/models
```

Route without inference:

```bash
curl --fail --silent --show-error \
  -H 'content-type: application/json' \
  -d '{"prompt":"Review this distributed transaction design","task_type":"architecture"}' \
  http://127.0.0.1:8090/v1/route
```

Chat:

```bash
curl --fail --silent --show-error \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain eventual consistency with an example."}],"task_type":"explanation","temperature":0.2,"max_tokens":1000,"metadata":{"project":"atw"}}' \
  http://127.0.0.1:8090/v1/chat
```

Errors use an explicit envelope:

```json
{
  "error": {
    "code": "MODEL_UNAVAILABLE",
    "message": "The selected local model is not installed.",
    "request_id": "uuid",
    "details": {
      "model": "qwen3:8b"
    }
  }
}
```

Normal Phase 1 Ollama chat requests send top-level `stream: false`. `local-fast` uses
`qwen3:4b-instruct`, a non-thinking direct-response model, so the provider sends ordinary
chat messages and preserves caller-provided system messages exactly. Hybrid Qwen3 models
such as `qwen3:8b` receive top-level `think: false` plus an internal `/no_think` system
directive when the internal provider request has thinking disabled. User-provided system
messages are preserved after the internal directive.

If Ollama returns HTTP 200 with `finish_reason` or `done_reason` set to `length`, the
provider returns `OUTPUT_TRUNCATED` rather than treating partial text as a successful final
answer. Other empty assistant responses return `EMPTY_MODEL_RESPONSE`. Responses that
expose high-confidence internal planning traces in visible content return
`REASONING_OUTPUT_LEAK` rather than being returned as successful assistant output.

## Routing Rules

Aliases:

- `local-fast` maps to `qwen3:4b-instruct`: non-thinking direct-response model for routine chat, definitions, summaries, extraction, and lightweight work.
- `local-general` maps to `qwen3:8b`: hybrid reasoning-capable model for architecture, debugging, security review, and complex analysis.

Scoring starts at `1` and is clamped to `0-10`.

- `+2` architecture or system design
- `+2` debugging or code review
- `+2` security analysis
- `+2` explicit multi-step reasoning, planning, comparison, or tradeoffs
- `+1` prompt over 2000 characters
- `+1` multiple messages
- `+1` code-like content
- `-1` short definition
- `-1` extraction, classification, or short summarization

Scores below `4` route to `local-fast`. Scores at or above `4` route to `local-general`.

Force a model with `force_model` or `--model` using only:

- `local-fast`
- `local-general`

Unknown aliases are rejected. The service does not silently fall back from 8B to 4B.

## Telemetry And Privacy

SQLite is initialized automatically at `./data/valhalla-ai.db` unless overridden.

One row is stored per inference request with request ID, timestamps, profile, task type, selected model, score, route reason, status, prompt length, message count, token counts when available, timings, error metadata, and user-provided metadata.

Full prompts and responses are not stored by default. `storage.log_content` exists for controlled local debugging, defaults to `false`, and should stay disabled for normal use.

## Tests

Default tests are offline and use fake providers or mocked HTTP transports:

```bash
cd services/ai
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Real Ollama validation is manual and separate:

```bash
cd services/ai
uv run uvicorn valhalla_ai.main:app --host 127.0.0.1 --port 8090
./scripts/smoke-test.sh
```

## Troubleshooting

Ollama executable missing:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Ollama connection refused:

```bash
sudo systemctl start ollama
curl http://127.0.0.1:11434/api/tags
```

Model not installed:

```bash
make ai-pull-models
```

8B model is slow on CPU:

Use `--model local-fast` for lightweight requests, reduce `--max-tokens`, or accept that `qwen3:8b` may be slow on CPU-first 16 GB machines.

Insufficient memory:

Close other memory-heavy applications, prefer `local-fast`, or use a machine with more RAM.

SQLite path permissions:

```bash
mkdir -p services/ai/data
test -w services/ai/data
```

Container cannot reach host Ollama:

Set `VALHALLA_AI_OLLAMA_URL` to the host address reachable from the container. Do not assume container `127.0.0.1` is host Ollama.

## Deferred Phase 2 Functionality

Phase 2 can consider RAG, tool execution, MCP, remote-provider policy, richer observability, and UI integration. None of those surfaces are reachable through Phase 1 code.
