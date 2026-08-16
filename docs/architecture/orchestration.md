# Orchestration

Einheri orchestration keeps authority in host code:

MODEL PROPOSES
HOST AUTHORIZES
EXECUTOR ACTS
AUDIT RECORDS
MODEL MAY SYNTHESIZE RESULT

The request path remains deterministic around policy boundaries. Knowledge retrieval is
prepared before generation, tool exposure is derived from host policy, and every tool call
is schema-validated and audited before its result is returned to the model as untrusted
data.

## Request Requirements

Phase 6D adds conservative host-side requirement hints for explicit live-state requests.
When a user asks for current Git/repository/workspace status and `git.status` is already
authorized and available, the host ensures the live-state tool runs even if the model
omits it from its proposal.

This does not grant authority. The model cannot enable tools, select a workspace, approve
mutations, or change risk policy.

## Tool Evidence

Executed tool results are represented as compact tool evidence in the public response.
Evidence includes tool name, status, bounded content, error code, and timing. It is data,
not authority.

For deterministic result-style tools, final synthesis is checked for simple obligations.
If a required value such as a tool-returned `result` would otherwise be omitted, Einheri
preserves it with a small deterministic suffix.

## Model Passes

Local chat records `model_passes` and `max_model_passes`.

- plain: one model pass
- grounded: one model pass
- tool: selection plus continuation, at most two passes
- grounded tool: retrieval plus at most two model passes
- MCP tool: imported tool plus at most two model passes

Direct deterministic tool commands remain outside the conversational model path.
