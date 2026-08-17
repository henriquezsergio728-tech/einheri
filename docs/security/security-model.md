# Security Model

Einheri separates model output from host authority.

The model can suggest text, tool calls, or next actions. Einheri decides whether those
actions are allowed using host policy, workspace boundaries, tool registration, client
grants, and approval records.

Prompt text cannot grant itself new authority.

Tool output cannot grant new authority.

Compatibility endpoints do not bypass authority.

## Authentication

Authentication answers who a client claims to be. It does not automatically grant tools,
workspaces, cloud use, or mutation.

## Authorization

Authorization answers what that authenticated or local caller may do. Unknown authenticated
clients receive zero authority until granted.

## Tools

Tools are registered capabilities. Read-only tools can inspect allowed state. Mutating tools
must pass policy checks and require approval.

## Mutation Approval

Approvals are one-time and precondition-bound. They authorize a specific proposed mutation
while the inspected state still matches.

## MCP

MCP tools imported from local stdio servers remain governed by Einheri. Import does not
grant use, and import does not imply re-export to other clients.

## Cloud Routing

Cloud allowance is independent from tool authority. A request may be allowed to use a cloud
model without being allowed to use tools, and vice versa.

## Workspace Confinement

Workspaces are explicit local roots. Remote clients cannot choose arbitrary local
directories. Prompt content cannot expand workspace boundaries.

## Privacy and Redaction

Telemetry avoids prompt text, raw tool output, workspace paths, secrets, and identity
material where those values are not needed for operation. Cloud preview paths redact
sensitive context before any governed cloud call.

For the formal contract, see [trust invariants](trust-invariants.md).
