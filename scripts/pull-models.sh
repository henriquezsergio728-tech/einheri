#!/usr/bin/env bash
set -euo pipefail

OLLAMA_URL="${VALHALLA_AI_OLLAMA_URL:-http://127.0.0.1:11434}"
LIGHT_MODEL="${VALHALLA_AI_LIGHT_MODEL:-qwen3:4b-instruct}"
GENERAL_MODEL="${VALHALLA_AI_GENERAL_MODEL:-qwen3:8b}"
EMBED_MODEL="${VALHALLA_AI_EMBED_MODEL:-qwen3-embedding:0.6b}"

if ! command -v ollama >/dev/null 2>&1; then
  echo "missing required command: ollama" >&2
  exit 1
fi

if ! curl --fail --silent --show-error "${OLLAMA_URL}/api/tags" >/dev/null; then
  echo "Ollama is not reachable at ${OLLAMA_URL}; start Ollama before pulling models." >&2
  exit 1
fi

cat <<EOF
This will download or update these local Ollama models:
  ${LIGHT_MODEL}
  ${GENERAL_MODEL}
  ${EMBED_MODEL}
EOF

ollama pull "${LIGHT_MODEL}"
ollama pull "${GENERAL_MODEL}"
ollama pull "${EMBED_MODEL}"

echo "models: ok"
