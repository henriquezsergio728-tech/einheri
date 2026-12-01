<!--
Thanks for contributing to Einheri. Please read CONTRIBUTING.md first.
Do not describe unfixed security vulnerabilities here; see SECURITY.md.
-->

## Summary

<!-- What does this PR change? One or two sentences. -->

## Motivation

<!-- Why is this needed? Link issues or TODO.md items, for example "Closes #123" or "TODO P1-03". -->

## Implementation details

<!-- Key design decisions, affected modules, anything reviewers should look at first. -->

## Tests performed

<!-- Paste the commands you ran and their results. CI runs the same gates. -->

- [ ] `uv run ruff check .`
- [ ] `uv run ruff format --check .`
- [ ] `uv run pytest -q`
- [ ] `uv run python -m compileall -q src`
- [ ] `git diff --check`
- [ ] Manual testing against a local Ollama model (describe below, if applicable)

## Documentation impact

- [ ] No user-facing change
- [ ] Docs updated (README, `docs/`, examples, or `docs/README.md` index)
- [ ] `CHANGELOG.md` updated under "Unreleased" (release-significant changes)

## Security and authority impact

<!--
Does this touch tool authority, mutation/approval, authentication, authorization, MCP
import/export/grants, cloud routing, workspace confinement, privacy/redaction, schema
migrations, backup/restore, or release security? If so, explain how
MODEL PROPOSES / HOST AUTHORIZES / EXECUTOR ACTS / AUDIT RECORDS is preserved.
-->

- [ ] No authority-sensitive area is affected
- [ ] Authority-sensitive area affected; explained above and covered by regression tests

## Breaking changes

<!-- API, CLI, configuration, schema, or SDK changes that need user action. Write "None" if none. -->

## DCO

- [ ] Every commit is signed off (`git commit -s`) under the Developer Certificate of Origin 1.1.
      I have the right to submit this contribution under the project's MIT License.
