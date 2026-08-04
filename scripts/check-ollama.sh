#!/usr/bin/env bash
set -euo pipefail

OLLAMA_URL="${VALHALLA_AI_OLLAMA_URL:-http://127.0.0.1:11434}"

if ! command -v ollama >/dev/null 2>&1; then
  cat >&2 <<'EOF'
ollama executable not found.

Fedora setup:
  curl -fsSL https://ollama.com/install.sh | sh
  sudo systemctl enable --now ollama
  sudo systemctl status ollama

If you install Ollama another way, make sure `ollama` is on PATH.
EOF
  exit 1
fi

if ! curl --fail --silent --show-error "${OLLAMA_URL}/api/tags" >/dev/null; then
  cat >&2 <<EOF
Ollama is installed but not reachable at ${OLLAMA_URL}.

Try:
  sudo systemctl start ollama
  ollama serve

If using a non-default endpoint, export VALHALLA_AI_OLLAMA_URL.
EOF
  exit 1
fi

echo "ollama: ok (${OLLAMA_URL})"
