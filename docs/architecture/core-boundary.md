# Core Boundary

Einheri's core trust direction remains:

MODEL PROPOSES
HOST AUTHORIZES
EXECUTOR ACTS
AUDIT RECORDS

The model can propose answers, tool calls, and mutations. The host owns policy,
workspace resolution, cloud consent, schema validation, and approval checks. The
executor runs only named, bounded capabilities that the host has authorized. The
audit layer records metadata for decisions and outcomes without making prompt
text, response text, raw file contents, patch bodies, or secret values normal
runtime logs.

Einheri application state is owned by Einheri. It includes the SQLite database,
workspace registry, knowledge collections, telemetry, budget ledgers, tool
execution rows, approval rows, outbound MCP configuration, inbound MCP exports,
principals, and grants.

Allowed shared external infrastructure:

- Ollama daemon and model files
- The operating system process, filesystem, and networking primitives needed to
  run explicitly configured local providers and MCP servers

Einheri does not share application state with Valhalla.

Current coupling removed:

- Active product runtime no longer depends on a Valhalla repository root,
  Valhalla shell launcher, Valhalla config path, or Valhalla SQLite database.
