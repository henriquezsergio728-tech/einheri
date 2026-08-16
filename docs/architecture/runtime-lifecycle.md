# Runtime Lifecycle

Phase 6B makes the native Einheri API a standalone foreground runtime.

## Boot

`ein serve` is the canonical local server command. It loads Einheri configuration, creates
the XDG config/data/cache directories, initializes the SQLite schema, rejects non-loopback
native API binds, prints startup metadata, and then starts the FastAPI app through uvicorn.

Startup metadata includes service identity, version, bind address, port, profile, config
path, and database path. It does not print secrets, prompts, responses, or API keys.

## Serve

The default native bind remains `127.0.0.1`. Phase 6B accepts explicit loopback binds with:

```bash
ein serve --host 127.0.0.1 --port 8090
```

Public unauthenticated API serving is out of scope. Non-loopback binds are rejected before
serving.

## Readiness

`/health` is cheap liveness. It returns service identity, profile, and version without
checking Ollama.

`/ready` checks writable SQLite state and bounded provider health. If SQLite is writable
but Ollama is down, the service reports degraded readiness instead of blocking startup.
If required local chat models are missing, readiness is not ready. Knowledge embedding
availability is reported separately and does not block chat readiness.

## Shutdown

The server runs in the foreground. Uvicorn handles SIGINT and SIGTERM, and the FastAPI
lifespan closes provider clients on shutdown. SQLite remains the durable source of truth
across restart.

## Errors

Configuration errors fail before serving with a concise CLI error. Port conflicts fail
before uvicorn starts. Provider-down requests return structured API errors rather than
waiting indefinitely.
