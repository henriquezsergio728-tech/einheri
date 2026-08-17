# OpenAI-Compatible API

Einheri implements an OpenAI-compatible chat completions subset. It is intended for generic
clients that can point an OpenAI-style base URL at a local server.

Base URL:

```text
http://127.0.0.1:8090/v1
```

Endpoint:

```text
POST /v1/chat/completions
```

## Supported

- `model`: `local-fast` or `local-general`
- `messages`: non-empty list of `system`, `user`, and `assistant` messages with string content
- `temperature`
- `max_tokens`
- `stream: true`

## Unsupported

- tools
- functions
- embeddings
- images/audio
- assistants API
- responses API
- arbitrary model IDs
- OpenAI account authentication semantics

Unsupported fields return a structured `400` error.

## Non-Streaming

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "local-fast",
    "messages": [
      {"role": "user", "content": "Say hello from Einheri."}
    ]
  }'
```

## Streaming

```bash
curl -N http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "local-fast",
    "stream": true,
    "messages": [
      {"role": "user", "content": "List three short integration checks."}
    ]
  }'
```

The stream ends with:

```text
data: [DONE]
```

## Open WebUI

Live Open WebUI GUI acceptance is optional/manual for Phase 6F. A typical configuration is:

- provider type: OpenAI-compatible
- base URL: `http://127.0.0.1:8090/v1`
- model: `local-fast`
- API key: any placeholder value if the UI requires one

Do not enable unsupported OpenAI features such as tools, embeddings, assistants, or
responses API against Einheri's subset.
