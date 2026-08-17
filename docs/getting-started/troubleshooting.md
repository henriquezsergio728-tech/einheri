# Troubleshooting

Start with:

```bash
ein doctor
```

## Ollama Unavailable

Symptom: `Ollama FAIL`, connection refused, or `/ready` reports local models unavailable.

Meaning: the local provider daemon is not reachable at the configured URL.

Next action:

```bash
ollama serve
curl -s http://127.0.0.1:11434/api/tags
```

## Model Not Installed

Symptom: `Model qwen3:4b-instruct WARN missing`.

Meaning: Ollama is running, but the configured model alias cannot route to an installed
model.

Next action:

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

## No Workspace

Symptom: `Workspace WARN unregistered` or grounded asks say project knowledge is not
initialized.

Meaning: the current directory is not registered.

Next action:

```bash
ein init --name my-workspace
```

## Knowledge Stale

Symptom: the CLI says workspace knowledge is not fresh.

Meaning: indexed files changed after the last completed index.

Next action:

```bash
ein index
```

## Port Occupied

Symptom: `ein serve` fails because the address is already in use.

Meaning: another process is bound to the selected port.

Next action:

```bash
ein serve --host 127.0.0.1 --port 8091
```

## Backpressure

Symptom: API error code `BACKPRESSURE`.

Meaning: local model concurrency is full and Einheri refused to queue indefinitely.

Next action: retry later, lower client concurrency, or adjust operational limits.

## MCP Server Unavailable

Symptom: `ein mcp doctor <name>` fails health or discovery.

Meaning: the configured stdio command cannot start or complete MCP discovery.

Next action:

```bash
ein mcp inspect <name>
ein mcp doctor <name>
```

Check command paths, arguments, working directory, and environment references.

## MCP Tool Not Allowed

Symptom: discovered MCP tool is `BLOCKED` or `UNCONFIGURED`.

Meaning: importing an MCP server did not grant tool authority.

Next action:

```bash
ein mcp refresh <name>
ein mcp allow-tool <name> <tool>
```

## Mutation Needs Approval

Symptom: a mutating tool returns an approval-required error.

Meaning: the host policy requires a one-time approval for the proposed mutation.

Next action: inspect the proposed operation, create the approval through the documented
approval flow, then retry while the preconditions still match.

## Database Schema Too New

Symptom: error code `DATABASE_SCHEMA_TOO_NEW`.

Meaning: this Einheri binary is older than the database schema.

Next action: install a compatible newer Einheri version before opening the database again.

## Backup Restore Validation Failure

Symptom: restore fails with checksum, format, or schema validation.

Meaning: the backup is damaged, unsupported, or not explicitly confirmed.

Next action:

```bash
ein backup inspect <backup.zip>
ein backup restore <backup.zip> --force
```
