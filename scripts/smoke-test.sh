#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${VALHALLA_AI_BASE_URL:-http://127.0.0.1:${VALHALLA_AI_PORT:-8090}}"

curl_json() {
  curl --fail --silent --show-error \
    -H 'content-type: application/json' \
    "$@"
}

curl_json "${BASE_URL}/health" >/dev/null
echo "health: ok"

curl_json "${BASE_URL}/ready" >/dev/null
echo "ready: ok"

curl_json "${BASE_URL}/v1/models" >/dev/null
echo "models: ok"

curl_json \
  -d '{"prompt":"Review this event sourcing architecture","task_type":"architecture","force_model":null}' \
  "${BASE_URL}/v1/route" >/dev/null
echo "route: ok"

curl_json \
  -d '{"messages":[{"role":"user","content":"Explain CAP theorem briefly."}],"task_type":"explanation","temperature":0.2,"max_tokens":1000,"metadata":{"source":"smoke-test"}}' \
  "${BASE_URL}/v1/chat" >/dev/null
echo "chat: ok"

echo "valhalla ai smoke test: ok"
