# Beta Readiness Checklist

Phase 6F separates technical beta readiness from public-community launch governance.

## Technical Adoption

- [x] INSTALL: user can install from approved wheel without cloning source
- [x] FIRST RUN: `ein doctor` gives actionable status
- [x] LOCAL INFERENCE: local Ollama prompt succeeds
- [x] KNOWLEDGE: workspace registration, indexing, and grounded ask are documented and covered by regressions
- [x] TOOLS: governed native tools retain authority checks
- [x] MCP: safe example MCP tool can be configured, discovered, allowed, and used
- [x] STREAMING: CLI, native SSE, OpenAI-compatible SSE, and SDK streaming work
- [x] OPENAI COMPATIBILITY: documented chat completions subset works
- [x] PYTHON SDK: external app consumes Einheri without server-internal imports
- [x] BACKUP: backup create/inspect/restore acceptance passes
- [x] UPGRADE/MIGRATION: schema migration state is current
- [x] CONTAINER: final image starts with persisted mounted state
- [x] SYSTEMD: generated user unit validates
- [x] SECURITY INVARIANTS: authority/privacy regressions pass
- [x] LICENSE: MIT package/license metadata present
- [x] CONTRIBUTIONS: MIT, DCO, and no-CLA rules remain clear
- [x] DOCUMENTATION: quickstart, install, concepts, integrations, troubleshooting, and security docs are linked

No technical Phase 6F adoption blocker remains after manual acceptance. This does not claim
GA, stable, production certification, PyPI publication, or full OpenAI API compatibility.

## Community/Governance Blockers

Phase 7A added the public governance files and automation. Remaining items are tracked as
Priority 0 in [TODO.md](../../TODO.md). `P0a` items gate the visibility change, and `P0b`
items gate the announcement (see [GitHub publication](github-publication.md)).

- [x] Code of Conduct published ([CODE_OF_CONDUCT.md](../../CODE_OF_CONDUCT.md), Contributor Covenant 2.1)
- [x] Code of Conduct enforcement contact designated (`P0a-01`)
- [x] security policy published ([SECURITY.md](../../SECURITY.md)): GitHub private vulnerability reporting is primary, and the maintainer email is the fallback
- [x] repository public; private vulnerability reporting enabled; best-effort targets stated (2026-12-01, `P0b-01`)
- [x] issue templates, pull request template, and contribution backlog published
- [x] repository description, topics, and labels configured (`P0a-03`)
- [x] README render check in the GitHub UI: links, anchors, diagram, and badge (2026-12-01, `P0a-06`)
- [ ] public announcement/release notes require maintainer approval (`P0b-07`)

These do not block a technical beta candidate, but they block broader public community
launch.

## Automation

- [x] CI workflow defined (`.github/workflows/ci.yml`): quality gates on Python 3.12 and 3.13, distribution build and verification, DCO check
- [x] release workflow defined (`.github/workflows/release.yml`): tag validation, gates, artifacts, checksums, SBOM, draft GitHub Release
- [x] first CI run on `main` passes on GitHub, and the DCO check is verified on a pull request (`P0a-02`)
- [x] `main` ruleset `28448331` requires a PR and the 4 CI checks; rebase-only merging (2026-12-01, `P0b-02`)
- [x] tag rulesets: `tags-immutable` `28448332` and `release-tag-creation` `28448334` (2026-12-01, `P0b-03`)
- [x] `release` environment restricted to `v*` tags (2026-12-01, `P0b-04`)
- [x] secret scanning and push protection enabled (0 alerts); Dependabot alerts and security updates enabled (2026-12-01, `P0b-05`)
- [x] release workflow passes for the first `v0.1.0` tag: run `46577087761`, published as a prerelease (2026-12-01, `P0b-06`)
- [x] Dependabot alerts triaged: 26 resolved, 0 open (2026-12-01, `P0b-08`)

## Optional Enhancements

- [ ] live Open WebUI GUI acceptance (`P1-03`)
- [ ] recorded demo or screenshots
- [x] packaged release artifacts attached to the first GitHub Release; checksums verified (2026-12-01, `P0b-06`)
- [x] CI badge in README (renders `passing` publicly)
