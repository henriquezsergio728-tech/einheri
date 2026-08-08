#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
URL="${VALHALLA_AI_LITELLM_URL:-http://127.0.0.1:4000}"

check_env() {
  local name="$1"
  if [[ -n "${!name:-}" ]]; then
    echo "${name}: set"
  else
    echo "${name}: missing"
    return 1
  fi
}

failures=0
if command -v uv >/dev/null 2>&1; then
  echo "uv: ok"
else
  echo "uv: missing"
  failures=$((failures + 1))
fi
[[ -f "${ROOT_DIR}/litellm.config.yaml" ]] && echo "config: rendered" || echo "config: not rendered"
check_env OPENAI_API_KEY || failures=$((failures + 1))
check_env VALHALLA_AI_OPENAI_FAST_MODEL || failures=$((failures + 1))
check_env VALHALLA_AI_OPENAI_EXPERT_MODEL || failures=$((failures + 1))
check_env LITELLM_MASTER_KEY || failures=$((failures + 1))

if [[ -n "${LITELLM_MASTER_KEY:-}" ]]; then
  if curl --silent --show-error --fail \
    -H "authorization: Bearer ${LITELLM_MASTER_KEY}" \
    "${URL}/v1/models" >/tmp/valhalla-litellm-models.json; then
    echo "gateway: reachable"
    grep -q '"cloud-fast"' /tmp/valhalla-litellm-models.json && echo "cloud-fast: advertised" || failures=$((failures + 1))
    grep -q '"cloud-expert"' /tmp/valhalla-litellm-models.json && echo "cloud-expert: advertised" || failures=$((failures + 1))
  else
    echo "gateway: unavailable"
    failures=$((failures + 1))
  fi
else
  echo "gateway: skipped auth check"
fi

exit "${failures}"
