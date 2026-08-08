#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${VALHALLA_AI_BASE_URL:-http://127.0.0.1:8090}"

need_jq() {
  if ! command -v jq >/dev/null 2>&1; then
    echo "jq is required for the hybrid smoke test" >&2
    exit 1
  fi
}

post_json() {
  local path="$1"
  local body="$2"
  curl --fail --silent --show-error \
    -H 'content-type: application/json' \
    -d "${body}" \
    "${BASE_URL}${path}"
}

need_jq

echo "health"
curl --fail --silent --show-error "${BASE_URL}/health" | jq .

echo "ready"
curl --fail --silent --show-error "${BASE_URL}/ready" | jq .

echo "cloud preview"
post_json "/v1/cloud/preview" \
  '{"messages":[{"role":"user","content":"API_KEY=secret-value"}],"execution_mode":"cloud_direct","allow_cloud":true,"sensitivity":"private","force_model":"cloud-fast"}' \
  | jq .

echo "local-first"
post_json "/v1/chat" \
  '{"messages":[{"role":"user","content":"Briefly explain local-first AI."}],"execution_mode":"local_first","allow_cloud":false}' \
  | jq '{request_id, provider, model_alias, cloud}'

echo "budget"
uv run val-ai budget --json | jq .

if [[ "${VALHALLA_AI_RUN_PAID_TESTS:-}" != "1" ]]; then
  echo "paid cloud request skipped; set VALHALLA_AI_RUN_PAID_TESTS=1 to opt in"
  exit 0
fi

echo "paid cloud-fast"
post_json "/v1/chat" \
  '{"messages":[{"role":"user","content":"Reply with one short sentence."}],"execution_mode":"cloud_direct","allow_cloud":true,"sensitivity":"public","force_model":"cloud-fast","max_tokens":32}' \
  | jq '{request_id, provider, model_alias, usage, cloud}'
