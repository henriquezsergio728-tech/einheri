# Host Independence

Phase 6A.2 introduces `EinheriPaths`, a small XDG path abstraction.

Default roots:

- config: `$XDG_CONFIG_HOME/einheri`, or `~/.config/einheri`
- data: `$XDG_DATA_HOME/einheri`, or `~/.local/share/einheri`
- cache: `$XDG_CACHE_HOME/einheri`, or `~/.cache/einheri`

Default files:

- config file: `config.yaml` under the config root
- database file: `einheri.db` under the data root

Overrides:

- `EINHERI_CONFIG` selects an explicit config file
- `EINHERI_DATABASE_PATH` selects an explicit SQLite database

The default database is not copied from Valhalla. A fresh Einheri install starts
with independent state at the configured XDG data root.

Workspace boundary:

- Workspaces are explicit registered canonical roots.
- Resolution uses the most specific registered ancestor of the invocation cwd.
- Non-Git workspaces support generic workspace tools.
- Git tools are optional capabilities and fail cleanly when the registered
  workspace is not a Git repository.
- Workspace file reads and patches remain confined by canonical path checks,
  symlink escape prevention, sensitive path restrictions, and mutation approval
  policy.

Current coupling removed:

- `EinheriPaths` removes repo-relative config/data defaults.
- Existing workspace storage/resolution now operates without any implicit
  Valhalla workspace binding.
- MCP state, approvals, tool executions, knowledge state, and workspace state
  are all stored in the configured Einheri database.
