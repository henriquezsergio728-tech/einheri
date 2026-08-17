# Five-Minute Quickstart

This guide gets a fresh user to a local response after prerequisites are installed.

## 1. Install Ollama

Einheri does not bundle Ollama or models. Install Ollama from the Ollama project, start the
daemon, then verify it:

```bash
curl -s http://127.0.0.1:11434/api/tags
```

Install the configured local models yourself:

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

## 2. Install Einheri

Recommended user install from a release wheel:

```bash
uv tool install ./einheri-0.1.0-py3-none-any.whl
ein --version
```

For development from a source checkout only:

```bash
UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ein --version
```

## 3. Diagnose First Run

```bash
ein doctor
```

Fix any `FAIL` items first. `WARN` items usually name the next command, such as `ein init`
or `ollama pull qwen3:4b-instruct`.

## 4. Ask a Plain Local Question

```bash
ein ask \
  "Explain in two short sentences what authentication and authorization mean." \
  --model local-fast \
  --no-knowledge
```

## 5. Start the API Server

In one terminal:

```bash
ein serve --host 127.0.0.1 --port 8090
```

In another terminal:

```bash
curl -s http://127.0.0.1:8090/health
curl -s http://127.0.0.1:8090/ready
curl -s http://127.0.0.1:8090/v1/models
```

## 6. Register a Workspace

Any local directory can be a workspace. Git is optional.

```bash
mkdir -p /tmp/einheri-demo-workspace
cat > /tmp/einheri-demo-workspace/notes.md <<'EOF'
Einheri is a governed, local-first AI runtime for applications and engineering environments.
Its host policy determines whether proposed actions are allowed.
EOF
cd /tmp/einheri-demo-workspace
ein init --name demo-workspace
```

## 7. Ask a Grounded Question

```bash
ein ask "What determines whether actions are allowed?" --model local-fast
```

If files change later:

```bash
ein index
```
