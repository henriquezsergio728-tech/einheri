# Streaming

Phase 6C adds responsive local streaming without changing Einheri authority.

The streaming path still enters the same orchestration service used by non-streaming chat:
routing, knowledge policy, tool policy, cloud authorization, privacy checks, telemetry, and
audit remain host-owned.

## Provider Events

Providers expose a small typed stream:

- `response.started`
- `response.delta`
- `response.completed`
- `response.error`

Raw provider objects are not public API. Ollama streaming chunks are normalized into this
contract, and the final completion carries the same normalized response fields as
non-streaming chat.

## CLI

`ein ask "..."` streams human-readable text by default. Diagnostics such as provider,
knowledge, and tool status stay on stderr. `--json` remains one final valid JSON document.
Use `--no-stream` to force the old buffered CLI behavior.

CLI output profiles are intentionally small:

- `concise`: lower default output budget for operator-style answers.
- `standard`: normal default.
- `detailed`: higher default output budget and skips the local-fast concision hint.

Profiles do not grant tools, cloud, workspace access, MCP grants, or mutation authority.

## Native API

`POST /v1/chat` remains non-streaming.

`POST /v1/chat/stream` returns server-sent events with structured payloads. Events may
include knowledge status, tool completion metadata, response deltas, and final completion
metadata. Streaming does not expose hidden prompts, secrets, raw provider internals, or
private reasoning.

## Cancellation

HTTP streaming stops forwarding output when the client disconnects. In-process cancellation
uses normal async generator cleanup and closes owned HTTP resources through provider/server
lifespans. CLI Ctrl-C terminates the foreground command cleanly.

## Metrics

Streaming completions include `first_token_ms` where available. Existing Ollama timing
metadata remains provider-reported and is only available at completion.
