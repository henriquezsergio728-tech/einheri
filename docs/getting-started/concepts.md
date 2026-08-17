# Concepts

Einheri is a governed, local-first AI runtime. It connects applications to model providers,
knowledge, tools, and MCP while keeping authority in host policy.

```text
APPLICATION / CLI
       |
       v
    EINHERI
       |
       +--> KNOWLEDGE
       |
       +--> GOVERNED TOOLS
       |
       +--> MCP
       |
       v
 HOST POLICY
       |
       v
 MODEL PROVIDER
```

## Host

The host is the environment that runs Einheri and owns policy. The model can propose an
action, but the host determines whether that action has authority.

## Model Provider

A provider performs inference. The default local provider is Ollama. Optional cloud routing
uses a governed gateway profile. Model selection is not authority selection.

## Workspace

A workspace is a registered local directory. It can be a Git repository, notes directory,
documentation folder, or any ordinary directory. Git is optional.

## Knowledge

Knowledge is local indexed content from a workspace or explicit collection. Einheri uses it
to ground answers. Indexing does not make the model authoritative.

## Tool

A tool is a governed capability. Read-only tools can inspect allowed state. Mutating tools
require approval and precondition checks.

## MCP

MCP lets Einheri import tools from local stdio MCP servers or expose approved tools through
Einheri's inbound MCP server. MCP import does not imply MCP re-export, and import does not
grant authority.

## Approval

Approvals are one-time and precondition-bound. They authorize a specific proposed mutation,
not future arbitrary behavior.

## Local and Cloud Routing

Local routing prefers local model providers. Cloud routing is optional and separately
governed by profile, request allowance, sensitivity policy, budget, and redaction.

## Native API

The native API exposes Einheri concepts directly: health, readiness, models, chat,
streaming chat, route preview, and cloud preview.

## OpenAI-Compatible API

The OpenAI-compatible API is a chat completions subset for generic clients. It does not
support the full OpenAI platform and does not bypass Einheri authority policy.
