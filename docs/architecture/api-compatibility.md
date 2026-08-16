# API Compatibility

Einheri exposes a small OpenAI-compatible chat completions subset for integration.

This is not full OpenAI API compatibility.

## Endpoint

```text
POST /v1/chat/completions
```

Supported request fields:

- `model`
- `messages`
- `temperature`
- `max_tokens`
- `stream`

Supported models are Einheri aliases:

- `local-fast`
- `local-general`

The model alias selects inference capability only. It does not alter tool authorization,
cloud permission, workspace access, sensitivity, or MCP grants.

Unsupported fields fail clearly with an `unsupported_field` error. Tools/functions,
parallel tool calls, arbitrary provider model names, OpenAI account features, billing,
files, assistants, and hosted vector stores are not implemented in this subset.

## Streaming

When `stream=true`, the endpoint emits SSE chunks:

```text
data: {...}
data: [DONE]
```

Chunks follow the broad `chat.completion.chunk` shape for assistant deltas. Final usage and
Einheri-specific timing metadata are available through the native API completion event; the
compatibility stream keeps the subset small.

## Governance

The compatibility endpoint calls the same orchestration service as native `/v1/chat`.
Compatibility is presentation, not authority.
