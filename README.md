# Einheri

Einheri is a governed, local-first AI runtime for applications and engineering environments.

MODEL PROPOSES
HOST AUTHORIZES
EXECUTOR ACTS
AUDIT RECORDS

Phase 1 routes requests between two local Ollama models. Phase 2 adds an optional governed hybrid profile that can call paid cloud models through a local LiteLLM gateway. Phase 3A adds project-scoped local knowledge indexing and retrieval with local Ollama embeddings.

The orchestrator, routing policy, logging, telemetry, and interfaces are the product. Ollama models are replaceable local providers.

## Standalone Runtime

Einheri uses standalone XDG state by default:

- config: `~/.config/einheri/config.yaml`
- data: `~/.local/share/einheri/einheri.db`
- cache: `~/.cache/einheri`

## User Install

Install from a release wheel without cloning the source repository:

```bash
uv tool install einheri-0.1.0-py3-none-any.whl
ein --version
ein doctor
```

`pipx install einheri-0.1.0-py3-none-any.whl` is also compatible when `pipx` is
available. Phase 6E prepares local release artifacts; it does not publish to PyPI.

## Development Install

From a source checkout:

```bash
uv sync --extra dev
uv run ein --version
```

## License And Contributions

Einheri is licensed under the MIT License. See [LICENSE](LICENSE).

Contributions are accepted under the MIT License with Developer Certificate of Origin
sign-off. See [CONTRIBUTING.md](CONTRIBUTING.md).

Run the native API in the foreground:

```bash
uv run ein serve --host 127.0.0.1 --port 8090
```

Ask streams human-readable output by default:

```bash
uv run ein ask "Summarize this project in two sentences."
```

Use `--json` for one final machine-readable response, or `--no-stream` to force buffered
CLI output.

`/health` is cheap liveness and does not require Ollama. `/ready` reports SQLite writability,
local model availability, cloud gateway state when enabled, and knowledge embedding
availability. If SQLite is healthy but Ollama is unavailable, the service can still start
and reports degraded readiness instead of waiting indefinitely.

Local model generation is bounded by configured concurrency. When capacity is exhausted,
Einheri returns structured `BACKPRESSURE` instead of queueing indefinitely. Chat timing
includes `model_passes`; deterministic direct tool commands still avoid model calls.
`/metrics` exposes bounded process counters without prompt text, request IDs, workspace
paths, tool arguments, JWT subjects, or raw tool output.

Workspace knowledge can be checked and refreshed explicitly:

```bash
uv run ein knowledge status <collection> --json
uv run ein knowledge refresh <collection> <path>
```

Grounded workspace asks do not silently refresh stale knowledge. If source files changed,
run `uv run ein index` or `uv run ein knowledge refresh ...` first.

Native HTTP chat:

```bash
curl http://127.0.0.1:8090/v1/chat \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

Native streaming chat:

```bash
curl -N http://127.0.0.1:8090/v1/chat/stream \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

OpenAI-compatible chat completions subset:

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local-fast","messages":[{"role":"user","content":"Hello"}]}'
```

Python client:

```python
from einheri import EinheriClient

with EinheriClient("http://127.0.0.1:8090") as client:
    print(client.health())
    print(client.chat("Hello")["content"])
    for event in client.chat_stream("Hello"):
        if event.get("event") == "response.delta":
            print(event["delta"], end="")
```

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
        +-- local embedding provider
        +-- project-scoped knowledge retrieval
        +-- controlled read-only tool policy kernel
        +-- response normalization
        +-- SQLite telemetry
        |
        v
Ollama on localhost
  |-- qwen3:4b-instruct
  |-- qwen3:8b
  `-- qwen3-embedding:0.6b
```

## Phase 1 Boundaries

Implemented: local Ollama chat, deterministic routing, structured-output helper, FastAPI, CLI, SQLite telemetry, readiness checks, scripts, and offline mocked tests.

Deferred in early phases: web search, external vector databases, long-term
memory, arbitrary shell/filesystem access, autonomous agents, Open WebUI,
authentication, and multi-tenancy.

## Phase 3A Knowledge Foundation

Knowledge collections are local project scopes such as `example`, `fin-core`, or
`personal-notes`. Phase 3A can index explicitly provided local files or directories into
SQLite, embed chunks through Ollama `/api/embed`, and return retrieved evidence through API
and CLI search. Retrieval results are not injected into `/v1/chat` yet; that is Phase 3B.

The default embedding model is `qwen3-embedding:0.6b`, configurable with
`EINHERI_EMBED_MODEL`. No cloud embedding provider exists in Phase 3A, and indexing or
search never sends source text through LiteLLM.

Source indexing has explicit local safety boundaries. Einheri refuses unrestricted roots
such as `/`, `~`, `/home`, and `/etc`; resolves paths canonically; skips symlinks that
escape the requested source root; ignores generated/vendor/cache paths such as `.git`,
`.venv`, `node_modules`, `target`, `dist`, `build`, `__pycache__`, and `.pytest_cache`; and
excludes common secret candidates including `.env`, `.env.*`, `*.pem`, `*.key`, and
credential/secret-named files. Document text and embedding vectors are not written to
normal telemetry or logs.

Workspace indexing records run state in SQLite. Before starting a new workspace index,
Einheri marks any stale `running` index run for that workspace as `interrupted`, sets
`error_code=INTERRUPTED`, and keeps the last completed run pointer intact. During indexing,
progress updates record discovered, processed, unchanged, changed, skipped, deleted, chunk,
and embedding-batch counts. A clean completion updates `last_indexed_at` and
`last_completed_index_run_id`; a keyboard interrupt marks the active run `interrupted` and
prints the retry hint to run `ein index` again. This lets a later index continue/reconcile
with source-hash idempotence instead of re-embedding unchanged material.

## Phase 2 Hybrid Gateway

Hybrid mode keeps Ollama direct and uses LiteLLM only as a cloud gateway:

```text
CLI / HTTP client
        |
        v
Einheri Orchestrator
        |
        +-- deterministic routing
        +-- sensitivity policy
        +-- secret scanner and redactor
        +-- SQLite budget reservation and settlement
        |
        +-------------------------------+
        |                               |
        v                               v
Direct Ollama Provider            LiteLLM Provider
local-fast/local-general          cloud-fast/cloud-expert
        |                               |
        v                               v
Local Ollama                     LiteLLM Proxy -> OpenAI API
```

Ollama bypasses LiteLLM so local inference has no cloud dependency. If LiteLLM is stopped, offline and local-only API/CLI requests still work. In hybrid readiness, local readiness returns HTTP 200 even when cloud is degraded.

Profiles:

- `offline`: cloud disabled, no LiteLLM connection attempted, cloud request fields rejected.
- `hybrid`: cloud aliases are configured, LiteLLM readiness is reported separately, cloud calls require request-level authorization.

Cloud execution modes:

- `local_only`: default; never calls LiteLLM.
- `local_first`: runs local route first; auto escalation only occurs in `cloud.escalation_mode=auto` and only with `allow_cloud=true`.
- `cloud_direct`: requires `allow_cloud=true`, allowed sensitivity, and budget reservation.
- `local_then_cloud_review`: runs one local draft, sends the redacted original request plus draft to `cloud-expert`, and performs exactly one cloud call.

Local project knowledge has a separate cloud boundary. Grounded requests may retrieve local
knowledge for Ollama, but knowledge-derived context is not eligible for LiteLLM/OpenAI unless
the request explicitly sets `allow_knowledge_cloud=true`. If a `local_first` request would
auto-escalate after using knowledge and that second consent is absent, Einheri suppresses
the cloud call, marks the route as `knowledge_cloud_not_allowed`, and returns the local
response. `cloud_direct` and `local_then_cloud_review` requests with knowledge are rejected
with `KNOWLEDGE_CLOUD_NOT_ALLOWED` unless both cloud permission and knowledge-cloud
permission are present. Cloud preview applies the same boundary before estimating budget or
redacting outbound messages.

Sensitivity:

- `public`: may use cloud when `allow_cloud=true`.
- `private`: may use cloud when `allow_cloud=true`; deterministic scanner redacts credentials first.
- `secret`: never sent to cloud.

The scanner detects high-confidence secrets including PEM private keys, recovery phrases, bearer tokens, JWT-like tokens, common API keys, GitHub tokens, secret-like environment assignments, authorization headers, and password-bearing database URLs. Critical findings block cloud. Credential findings are replaced with typed placeholders such as `[REDACTED_API_KEY_1]`. Broad PII detection is intentionally out of scope; ordinary emails, UUIDs, hashes, wallet addresses, and code literals are not treated as secrets by themselves.

Budgets use SQLite UTC-day accounting. Defaults are a `$2.00` daily limit, `$0.25` per request, `$0.05` reservation for `cloud-fast`, and `$0.25` reservation for `cloud-expert`. LiteLLM-reported cost is telemetry by default and is not trusted for settlement unless `EINHERI_TRUST_LITELLM_REPORTED_COST=true` is explicitly configured. If trusted cost is unavailable after a successful cloud call, Einheri conservatively charges the reservation. It never invents provider prices.

ChatGPT subscriptions do not configure this service. Real cloud calls require a provider API key, provider billing, physical model names, and an internal LiteLLM master key. Paid validation can incur charges and must be explicitly enabled with `EINHERI_RUN_PAID_TESTS=1`.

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
ollama pull qwen3-embedding:0.6b
```

Override names when needed:

```bash
EINHERI_LIGHT_MODEL=qwen3:4b-instruct \
EINHERI_GENERAL_MODEL=qwen3:8b \
EINHERI_EMBED_MODEL=qwen3-embedding:0.6b \
make ai-pull-models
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
cd .
uv run uvicorn einheri.main:app --host 127.0.0.1 --port 8090
```

The API binds to localhost by default.

Optional Compose profile:

```bash
docker compose --profile ai up ai
```

When running in a container, `127.0.0.1` inside the container is not the host. Configure `EINHERI_OLLAMA_URL`, for example `http://host.docker.internal:11434` if your container runtime supports it.

## Hybrid Setup

Native LiteLLM gateway:

```bash
cd .
export OPENAI_API_KEY=
export EINHERI_OPENAI_FAST_MODEL=
export EINHERI_OPENAI_EXPERT_MODEL=
export LITELLM_MASTER_KEY=
gateway/run-gateway.sh
```

The gateway binds to `127.0.0.1:4000` by default and uses `gateway/litellm.config.yaml.template`. The checked-in config uses LiteLLM `model_list` aliases and `os.environ/NAME` references for physical OpenAI model IDs and credentials. The orchestrator should receive only:

```bash
export EINHERI_PROFILE=hybrid
export EINHERI_CLOUD_ENABLED=true
export EINHERI_LITELLM_URL=http://127.0.0.1:4000
export EINHERI_LITELLM_KEY="$LITELLM_MASTER_KEY"
```

Optional Compose gateway:

```bash
docker compose --profile ai-hybrid up ai-litellm
```

This profile is separate from `ai`; normal local AI startup does not pull or start LiteLLM.

## CLI Usage

From `.`:

```bash
uv run ein status
uv run ein models
uv run ein route "Review this event sourcing architecture"
uv run ein ask "Explain CAP theorem" --task-type explanation
uv run ein ask "Explain CAP theorem" --json
uv run ein ask "Cloud hello" --mode cloud_direct --allow-cloud --model cloud-fast
uv run ein ask "Review this answer" --mode local_then_cloud_review --allow-cloud
uv run ein cloud-preview "API_KEY=secret-value" --mode cloud_direct --allow-cloud --model cloud-fast
uv run ein budget
uv run ein usage --days 7
uv run ein history --limit 20
uv run ein doctor
uv run ein knowledge collections
uv run ein knowledge create example
uv run ein knowledge index example ~/Einheri
uv run ein knowledge status example
uv run ein knowledge search example "How does local inference work?"
uv run ein knowledge delete example
```

From an installed environment:

```bash
ein status
ein ask "Explain CAP theorem"
ein knowledge search example "How does local inference work?"
```

The standalone package entrypoint preserves the caller working directory for
workspace-aware commands. From an unregistered directory, `ein ask ...` runs
local AI with no automatic knowledge selection or workspace creation. From a
registered workspace or child directory, workspace-associated knowledge is
selected automatically unless `--no-knowledge` or an explicit `--knowledge ...`
override is supplied.

Workspace resolution starts from the original invocation directory. `ein init`
canonicalizes that directory, using the enclosing Git root when one exists, and
registers it as the workspace root. Later
workspace-aware commands compare the caller directory with registered canonical
roots; an exact root match or child path match selects that workspace. If
multiple registered roots match, the deepest/most-specific root wins.

Phase 4A adds a controlled read-only tool runtime. The model may propose a tool
call, but host code validates the typed input, authorizes it through
deterministic policy, executes it through the trusted registry, bounds the
result, records metadata-only audit telemetry, and then gives the bounded result
back to the model as untrusted data.

```bash
ein capabilities
ein doctor
ein inspect workspace
ein git status
ein git diff --stat
ein git log --limit 5
ein mcp add demo --command /path/to/server --arg "--stdio"
ein mcp refresh demo
ein mcp allow-tool demo tool_name --risk READ_ONLY
ein mcp enable demo
ein mcp tools demo
ein tools list
ein tools run workspace.info
ein tools run workspace.files '{"path":".","depth":1,"limit":10}'
ein tools run workspace.read '{"path":"./README.md","start_line":1,"end_line":20}'
ein tools run knowledge.search '{"query":"cloud budget behavior","mode":"lexical","top_k":3}'
ein ask "What workspace am I currently in? Use a tool if useful." --tools
```

Ask vs inspect: use deterministic operator commands for authoritative live
state, and use `ein ask ... --tools --no-knowledge` when the model should
interpret bounded local tool results. Runtime capability questions should start
with `ein capabilities`; they should not depend on RAG.

The read-only tools include `system.capabilities`, `workspace.info`,
`workspace.files`, `workspace.read`, `knowledge.search`, `git.status`,
`git.diff`, and `git.log`. They are local, bounded, and separate from automatic
grounded retrieval. `workspace.read` can read bounded UTF-8 text from allowed
workspace files, but shared workspace path policy denies sensitive files,
absolute paths, parent traversal, binary files, and symlink escapes. Git tools
use a dedicated allowlisted adapter, not generic shell execution. Tool results
never create independent permission to use cloud models, and Phase 4 does not
add arbitrary subprocesses, agents, or auto-update behavior.

Phase 4C adds one controlled mutating tool: `workspace.patch`. It is not exposed
by `--tools` alone. The host/client must explicitly pass `--allow-mutations`,
and every invocation still requires an exact preview, human approval, precondition
hash verification, atomic file replacement, and a single-use approval record.
Prompt text such as "use a tool" or "edit this file" never authorizes mutation.

```bash
ein tools run workspace.patch '{"path":"README.md","operations":[{"expected_text":"old","replacement_text":"new"}]}' --allow-mutations
ein approvals list
ein approvals show <approval-id>
ein approvals deny <approval-id>
```

`workspace.patch` only performs exact text replacement inside a registered
workspace. The shared workspace path policy denies sensitive files, binary
files, absolute paths, parent traversal, and symlink traversal. Approval and
execution audit rows store metadata such as hashes, path, status, timing, and
line counts; they do not store raw prompts, file contents, or patch bodies.

Phase 4D makes Einheri an MCP host/client for explicitly configured local stdio
MCP servers. Phase 4E stores normal MCP configuration durably in SQLite so a
configured server survives new shells and service restarts without relying on a
long environment JSON blob. MCP is an interoperability boundary, not an
authorization boundary: server tool names, descriptions, annotations, schemas,
and results are treated as untrusted data. Discovery does not import tools by
itself. Operators must refresh discovery, allowlist each imported tool with a
Einheri `READ_ONLY` risk classification, and enable the server before the tool
appears in the normal registry as `mcp.<server>.<tool>`.

```bash
ein mcp add demo --command /absolute/mcp-server --arg "--stdio"
ein mcp refresh demo
ein mcp allow-tool demo add --risk READ_ONLY
ein mcp enable demo
ein tools run mcp.demo.add '{"a":37,"b":58}'
```

Persistent MCP state records command identity, argv, cwd, discovery snapshots,
schema hashes, allowlist decisions, enabled state, and environment variable
references. It does not store secret values. Use env refs to pass selected host
variables by name at launch time:

```bash
ein mcp env-ref set demo API_TOKEN EINHERI_DEMO_API_TOKEN
ein mcp env-ref list demo
```

If `EINHERI_MCP_SERVERS_JSON` is set, it remains an explicit ephemeral
override for tests and experiments. While that override is active, persistent
MCP mutation commands fail with `MCP_CONFIG_OVERRIDE_ACTIVE` instead of writing
to SQLite. Phase 4E intentionally supports local stdio MCP only. Remote HTTP
MCP, OAuth, SSE, and exposing Einheri itself as an MCP server are deferred. The
model cannot choose MCP executables, argv, cwd, or environment; those come only
from operator configuration. MCP subprocesses receive a minimal environment plus
explicitly configured values, not the full host environment.

Tool controls are configured with `EINHERI_TOOLS_ENABLED`,
`EINHERI_MAX_TOOL_CALLS_PER_REQUEST`,
`EINHERI_TOOL_RESULT_MAX_CHARS`, and
`EINHERI_TOOL_TIMEOUT_SECONDS`. Mutation approval expiry is controlled by
`EINHERI_TOOL_APPROVAL_TTL_SECONDS`.

For local performance work, `ein benchmark "..."` runs the same local
orchestration path but prints metadata only: retrieval time, context size,
evidence counts, provider latency, Ollama token counts when available, and
finish status. Use `--knowledge-top-k`, `--knowledge-context-chars`,
`--knowledge-max-chunks-per-source`, `--max-tokens`, and `--model` to compare
grounded configurations without changing stored knowledge or making cloud
calls.

Interactive grounded CLI asks use a measured local daily-driver profile by
default when workspace or explicit knowledge is active: `local-fast`,
`top_k=3`, `context_max_chars=4000`, `max_chunks_per_source=1`, and
`max_tokens=384`. Grounded `local-fast` requests also set Ollama
`num_ctx=4096` by default because the measured prompt plus response budget fits
well below that window and the model advertises a much larger maximum context.
Override it with `EINHERI_LOCAL_FAST_GROUNDED_NUM_CTX` when testing local
model behavior. Plain local CLI asks without knowledge use a smaller
interactive `local-fast` output budget of `max_tokens=256` plus a concise answer
instruction unless the prompt explicitly asks for detail. The chat API schema
default remains `max_tokens=1000` for compatibility; API normalization is a
future milestone. Explicit CLI flags override the interactive retrieval/output
defaults.

`ein knowledge eval example` runs the small built-in Einheri retrieval
diagnostic set and classifies top sources against expected file families. It is
intended for source-level retrieval inspection, not answer grading.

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
EINHERI_HOST
EINHERI_PORT
EINHERI_PROFILE
EINHERI_OLLAMA_URL
EINHERI_LIGHT_MODEL
EINHERI_GENERAL_MODEL
EINHERI_EMBED_MODEL
EINHERI_DATABASE_PATH
EINHERI_REQUEST_TIMEOUT
EINHERI_LOG_LEVEL
EINHERI_CLOUD_ENABLED
EINHERI_CLOUD_ESCALATION_MODE
EINHERI_LITELLM_URL
EINHERI_LITELLM_KEY
EINHERI_CLOUD_FAST_ALIAS
EINHERI_CLOUD_EXPERT_ALIAS
EINHERI_CLOUD_BUDGET_MODE
EINHERI_CLOUD_DAILY_BUDGET_USD
EINHERI_CLOUD_PER_REQUEST_BUDGET_USD
EINHERI_CLOUD_FAST_INPUT_USD_PER_1M_CEILING
EINHERI_CLOUD_FAST_OUTPUT_USD_PER_1M_CEILING
EINHERI_CLOUD_FAST_MAX_OUTPUT_TOKENS
EINHERI_CLOUD_EXPERT_INPUT_USD_PER_1M_CEILING
EINHERI_CLOUD_EXPERT_OUTPUT_USD_PER_1M_CEILING
EINHERI_CLOUD_EXPERT_MAX_OUTPUT_TOKENS
EINHERI_CLOUD_COST_SAFETY_MULTIPLIER
EINHERI_CLOUD_AUTO_THRESHOLD
EINHERI_CLOUD_TIMEOUT
EINHERI_CLOUD_CONTENT_LOGGING
EINHERI_TRUST_LITELLM_REPORTED_COST
EINHERI_KNOWLEDGE_ENABLED
EINHERI_EMBED_TIMEOUT
EINHERI_KNOWLEDGE_CHUNK_CHARS
EINHERI_KNOWLEDGE_CHUNK_OVERLAP
EINHERI_KNOWLEDGE_MAX_VECTOR_CANDIDATES
EINHERI_KNOWLEDGE_BATCH_SIZE
```

## Cloud Budgets

Hybrid production defaults to `budget mode: hard` with `reservation basis:
configured_cost_ceiling`. Einheri does not hard-code provider prices. Operators configure
per-alias input/output USD ceilings per million tokens, a safety multiplier, and an alias
maximum output token ceiling.

Before a cloud call, Einheri reserves a conservative upper bound using the UTF-8 byte
length of the redacted cloud messages as the input token upper bound plus the effective
output token ceiling. Calls are rejected before provider execution when ceilings are
missing, invalid, above the per-request limit, above the remaining daily limit, or when a
caller requests more output tokens than the alias allows.

LiteLLM-reported response cost is telemetry by default, not a settlement authority.
`EINHERI_TRUST_LITELLM_REPORTED_COST` defaults to `false`, so a successful cloud
request records any provider-reported cost as `provider_reported_cost_usd`, leaves
`actual_cost_usd` unset, and charges the full reservation as `charged_cost_usd`. This keeps
hard budgets conservative when a gateway cost map is missing, stale, or provider-estimated.

Operators may set `EINHERI_TRUST_LITELLM_REPORTED_COST=true` only after validating that
their LiteLLM gateway reports reliable costs for the configured aliases. In that mode,
Einheri treats the reported cost as `actual_cost_usd`, settles `charged_cost_usd` to that
amount, and releases unused reservation. If the trusted actual cost exceeds the
configured-ceiling reservation, Einheri records `budget_estimate_breach` and blocks further
cloud calls for that alias until configuration is corrected or the process is restarted. If
LiteLLM does not supply a cost, the reservation is charged conservatively in either mode.

LiteLLM can be configured with operator-provided model pricing through its gateway
configuration, but Einheri does not hard-code provider prices. The generated gateway
template currently keeps model IDs and API keys environment-driven; custom gateway pricing
should be supplied and validated by the operator before enabling reported-cost trust.

The compatibility mode `admission` can use fixed alias reservations for call admission, but
that is not a provider-charge guarantee and should not be described as a hard spending
ceiling.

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

Cloud preview:

```bash
curl --fail --silent --show-error \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Review this: API_KEY=secret-value"}],"execution_mode":"cloud_direct","allow_cloud":true,"sensitivity":"private","force_model":"cloud-fast"}' \
  http://127.0.0.1:8090/v1/cloud/preview
```

Cloud direct:

```bash
curl --fail --silent --show-error \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with one short sentence."}],"execution_mode":"cloud_direct","allow_cloud":true,"sensitivity":"public","force_model":"cloud-fast","max_tokens":32}' \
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

## Hybrid Troubleshooting

- Gateway unavailable: `/ready` shows `status: degraded` in hybrid mode. Local-only requests still work. Check `gateway/check-gateway.sh`.
- Invalid API key: cloud calls return `CLOUD_AUTH_FAILED`; rotate the provider key or LiteLLM master key without printing either value.
- Rate limit: cloud calls return `CLOUD_RATE_LIMITED`; Einheri does not silently switch aliases.
- Budget exceeded: cloud calls return `CLOUD_BUDGET_EXCEEDED`; inspect `uv run ein budget` and the configured pricing ceilings.
- Model unavailable: check `EINHERI_OPENAI_FAST_MODEL`, `EINHERI_OPENAI_EXPERT_MODEL`, and LiteLLM `/v1/models`.
- Redaction blocked content: critical secrets such as private keys and password-bearing database URLs return `SENSITIVE_CONTENT_BLOCKED`.
- Unknown cost: successful cloud calls with no reliable provider cost charge the conservative reservation amount.

## Hybrid Smoke Test

```bash
./scripts/smoke-test-hybrid.sh
```

The smoke test validates local API health, hybrid readiness, cloud preview, local-first behavior, and budget output. It skips paid cloud calls unless `EINHERI_RUN_PAID_TESTS=1`.

## Privacy Limits

Prompt and response content remain unlogged by default. Cloud content logging requires a separate explicit opt-in and should remain disabled for normal operation. Einheri records finding types and counts, not original secret values. LiteLLM/OpenAI keys are not stored in SQLite.

## Deferred Phase 3B+

Chat-time RAG injection, final chat UI, MCP/tools, autonomous agents, browser/web crawling,
PDF OCR, image ingestion, external vector databases, long-term memory, multiple paid
providers, streaming, and provider-side tools remain deferred.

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

SQLite is initialized automatically at the XDG data path, usually
`~/.local/share/einheri/einheri.db`, unless overridden.

One row is stored per inference request with request ID, timestamps, profile, task type, selected model, score, route reason, status, prompt length, message count, token counts when available, timings, error metadata, and user-provided metadata.

Full prompts and responses are not stored by default. `storage.log_content` exists for controlled local debugging, defaults to `false`, and should stay disabled for normal use.

## Tests

Default tests are offline and use fake providers or mocked HTTP transports:

```bash
cd .
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Real Ollama validation is manual and separate:

```bash
cd .
uv run uvicorn einheri.main:app --host 127.0.0.1 --port 8090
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
mkdir -p ./data
test -w ./data
```

Container cannot reach host Ollama:

Set `EINHERI_OLLAMA_URL` to the host address reachable from the container. Do not assume container `127.0.0.1` is host Ollama.

## Deferred Later Functionality

Phase 3B can inject retrieved knowledge into local chat with explicit citations. Later phases can
add the final chat UI, MCP/tools, autonomous agents, richer observability, and additional governed
providers. Phase 3A does not expose those surfaces.
