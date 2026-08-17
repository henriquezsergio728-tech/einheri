# Installation

Einheri installation is separate from Ollama installation. Einheri provides the runtime,
policy, APIs, CLI, and SDK. Ollama provides local model serving.

## Recommended For Users: uv Tool

Install from a release wheel without cloning the source repository:

```bash
uv tool install ./einheri-0.1.0-py3-none-any.whl
ein --version
ein doctor
```

Phase 6F does not publish to PyPI. Use the wheel from an approved release artifact.

## Users: pip-Compatible Wheel

Use a virtual environment, `pipx`, or another pip-compatible installer:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install ./einheri-0.1.0-py3-none-any.whl
ein --version
```

## Users: Container

Build or pull an approved image, then mount persistent XDG state:

```bash
mkdir -p ./einheri-data ./einheri-config ./einheri-cache
podman run --rm --network host \
  -v "$PWD/einheri-data:/data:Z" \
  -v "$PWD/einheri-config:/config:Z" \
  -v "$PWD/einheri-cache:/cache:Z" \
  einheri:phase6e \
  ein serve --host 127.0.0.1 --port 8090
```

See [container operations](../operations/container.md).

## Development Only: Source Checkout

Use this path when changing Einheri itself:

```bash
git clone https://codeberg.org/Serge728/einheri.git
cd einheri
UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ein --version
```

Normal users should not need a source checkout.
