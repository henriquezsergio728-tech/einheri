#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${ROOT_DIR}/litellm.config.yaml"

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "${name} is required" >&2
    exit 1
  fi
}

require_env OPENAI_API_KEY
require_env EINHERI_OPENAI_FAST_MODEL
require_env EINHERI_OPENAI_EXPERT_MODEL
require_env LITELLM_MASTER_KEY

python "${ROOT_DIR}/render-config.py" >/dev/null
export DEBUG="${EINHERI_LITELLM_DEBUG:-false}"

exec uv run --with 'litellm[proxy]' --with 'fastapi<0.121' litellm \
  --config "${CONFIG_FILE}" \
  --host "${EINHERI_LITELLM_HOST:-127.0.0.1}" \
  --port "${EINHERI_LITELLM_PORT:-4000}"
