# Native API

Default local base URL:

```text
http://127.0.0.1:8090
```

Start the server:

```bash
ein serve --host 127.0.0.1 --port 8090
```

## Health

```bash
curl -s http://127.0.0.1:8090/health
```

## Readiness

```bash
curl -s http://127.0.0.1:8090/ready
```

## Models

```bash
curl -s http://127.0.0.1:8090/v1/models
```

## Chat

```bash
curl -s http://127.0.0.1:8090/v1/chat \
  -H 'content-type: application/json' \
  -d '{
    "messages": [
      {"role": "user", "content": "Explain Einheri in one sentence."}
    ],
    "force_model": "local-fast"
  }'
```

## Streaming Chat

```bash
curl -N http://127.0.0.1:8090/v1/chat/stream \
  -H 'content-type: application/json' \
  -d '{
    "messages": [
      {"role": "user", "content": "Give three concise adoption tips."}
    ],
    "force_model": "local-fast"
  }'
```

Native streaming emits server-sent events such as `response.started`,
`response.delta`, and `response.completed`.
