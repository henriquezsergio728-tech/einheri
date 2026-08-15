# Phase 6A.2 Acceptance

Baseline before edits:

- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q`: 212 passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .`: passed
- `UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .`: passed

Fresh-state acceptance used:

- `XDG_CONFIG_HOME=/tmp/einheri-6a2/config`
- `XDG_DATA_HOME=/tmp/einheri-6a2/data`
- `XDG_CACHE_HOME=/tmp/einheri-6a2/cache`
- disposable Git workspace: `/tmp/einheri-phase6a2-workspace`
- disposable non-Git workspace: `/tmp/einheri-phase6a2-nongit`

Observed standalone paths:

- config: `/tmp/einheri-6a2/config/einheri/config.yaml`
- data: `/tmp/einheri-6a2/data/einheri`
- cache: `/tmp/einheri-6a2/cache/einheri`
- database: `/tmp/einheri-6a2/data/einheri/einheri.db`

Acceptance results:

- `ein perf status --json` reported service `einheri` and the XDG paths above.
- `ein status` started with no workspace and reported the standalone database.
- `ein doctor` reported config, data, cache, SQLite, workspace, tool runtime,
  approval storage, and mutation policy without requiring any Valhalla state.
- A registered Git workspace outside both repositories resolved correctly.
- `workspace.info`, `workspace.files`, and `workspace.read` succeeded.
- `git.status`, `git.diff`, and `git.log` succeeded in the Git workspace.
- A registered non-Git workspace supported generic workspace tools, while
  `git.status` failed cleanly.
- `workspace.patch` produced an exact preview and approval record in standalone
  state, then denied in non-interactive mode without mutating the file.
- Outbound MCP discovery saw `add`, `echo`, `env_check`, and
  `new_unconfigured`; only `add` was allowlisted and `mcp.demo.add` succeeded.
- State enumeration showed workspaces, knowledge collections, tool executions,
  approvals, MCP server config, and MCP policy in the standalone database.

Ollama was not reachable in the acceptance environment, so model-dependent
knowledge indexing and grounded ask were validated through the existing fake
provider regression tests rather than live CLI inference.

Einheri may use Ollama as shared external infrastructure. Einheri does not
share application state with Valhalla.
