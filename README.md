# Einheri

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Einheri is a governed, local-first AI runtime for applications and engineering
environments.

The model proposes actions. Einheri's host policy determines authority.

## Why Einheri

Einheri gives applications a local AI runtime with clear authority boundaries:

- local-first inference through Ollama
- optional governed cloud escalation through a local LiteLLM gateway
- workspace knowledge indexed from local files and directories
- governed native tools with approval for mutation
- governed MCP import and MCP server export
- native streaming and an OpenAI-compatible chat completions subset
- a small Python HTTP client for application integration
- non-custodial model semantics: prompt text and tool output never grant authority

Einheri does not bundle Ollama or model weights. Install and manage local model providers
separately.

## Quick Start

Start with the copy/paste guide:

- [Five-Minute Quickstart](docs/getting-started/quickstart.md)
- [Installation](docs/getting-started/installation.md)
- [Troubleshooting](docs/getting-started/troubleshooting.md)

After installing Einheri and Ollama models, a plain local prompt looks like this:

```bash
ein doctor
ein ask "Explain what Einheri does in two short sentences." --model local-fast --no-knowledge
```

To run the HTTP API:

```bash
ein serve --host 127.0.0.1 --port 8090
curl -s http://127.0.0.1:8090/health
```

## Python SDK

Einheri includes a small HTTP client. It connects to a running Einheri server and does not
import server internals.

```python
from einheri import EinheriClient

with EinheriClient("http://127.0.0.1:8090") as client:
    print(client.health())
    print(client.chat("Say hello in one sentence.", model="local-fast")["content"])
```

See [Python SDK docs](docs/integrations/python-sdk.md) and
[examples/python-client](examples/python-client/).

## OpenAI-Compatible API

Einheri implements an OpenAI-compatible chat completions subset for generic consumers:

```bash
curl -s http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"local-fast","messages":[{"role":"user","content":"Hello"}]}'
```

Only the documented subset is supported. See
[OpenAI-compatible docs](docs/integrations/openai-compatible.md) and
[examples/openai-compatible](examples/openai-compatible/).

## Knowledge

Register any local directory as a workspace and index knowledge from local files:

```bash
cd /path/to/your/workspace
ein init --name my-workspace
ein ask "What is this workspace about?" --model local-fast
```

Git is optional. Einheri can index ordinary directories, notes, docs, and projects.

## Tools & MCP

Einheri can expose governed native tools and import local stdio MCP servers. Importing an
MCP server does not grant authority by itself; the host policy must still allow individual
tools.

Start with [MCP integration docs](docs/integrations/mcp.md) and
[examples/mcp-tool](examples/mcp-tool/).

## Running as a Service

Einheri can run as a foreground server, user systemd service, or container:

- [systemd operations](docs/operations/systemd.md)
- [container operations](docs/operations/container.md)
- [backup and restore](docs/operations/backup-restore.md)

## Security Model

Core authority rules:

- model selection is not authority selection
- authentication is not authorization
- prompt text cannot grant itself new authority
- tool output cannot grant new authority
- compatibility endpoints do not bypass host policy

Read the approachable [security model](docs/security/security-model.md) or the formal
[trust invariants](docs/security/trust-invariants.md).

## Documentation

Use [docs/README.md](docs/README.md) as the documentation map.

Key guides:

- [Concepts](docs/getting-started/concepts.md)
- [Native API](docs/integrations/native-api.md)
- [Python SDK](docs/integrations/python-sdk.md)
- [OpenAI-compatible API](docs/integrations/openai-compatible.md)
- [Beta readiness](docs/release/beta-readiness.md)

## Contributing

Einheri is MIT licensed. Contributions require Developer Certificate of Origin sign-off and
do not require a Contributor License Agreement.

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
