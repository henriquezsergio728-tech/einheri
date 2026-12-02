# Changelog

## Unreleased

## 0.1.1 - 2026-12-01

### Fixed

- MCP server JWKS verification rejected tokens signed with a rotated key under
  PyJWT >= 2.14, because of PyJWT's new 30-second refresh cooldown for unknown key IDs.
  Installs of 0.1.0 resolve PyJWT 2.15.1, so 0.1.0 users of JWKS mode should upgrade.

### Security

- Require `pyjwt[crypto]>=2.15.1`. `uv.lock` is refreshed for certifi, httpx2, mcp,
  opentelemetry-api, and PyJWT advisories.

### Notes

- JWKS refresh is no longer rate-limited by PyJWT (`cooldown_duration=0`), so each token
  with an unknown key ID triggers one bounded JWKS fetch. See `TODO.md` `P1-14`.

## 0.1.0 - 2026-12-01

- Phase 7A public repository preparation: GitHub Actions CI (Ruff, pytest on Python 3.12
  and 3.13, compile and whitespace checks, wheel/sdist build and verification, DCO check on
  pull requests) and a tag-triggered release workflow that creates a draft GitHub Release
  with checksums, SBOM, and release manifest. Adds `CODE_OF_CONDUCT.md`, `SECURITY.md`,
  issue and pull request templates, Dependabot for GitHub Actions, `TODO.md` contribution
  backlog, and a GitHub publication guide. Expands README and CONTRIBUTING.md, completes
  package metadata, renames `.env.example` variables to the `EINHERI_` prefix, and extends
  `.gitignore` for local state and build output. GitHub is now the primary repository.
- Phase 6F adoption and beta-readiness work: public README restructuring,
  getting-started guides, integration documentation, source-independent examples,
  troubleshooting, security explainer, beta checklist, and consumer acceptance plan.
- Initial standalone release candidate capabilities include local inference, governed cloud
  escalation, workspace knowledge, governed native tools, MCP import/server capabilities,
  streaming, an OpenAI-compatible chat completions subset, Python SDK, backup/migrations,
  and package/container deployment.
- Phase 6E release engineering: distribution contracts, migrations, backup/restore,
  service/container documentation, release metadata, and installed-package validation.

### Phase 6D

- Mixed knowledge and tool orchestration, model pass accounting, bounded concurrency,
  backpressure, metrics, request correlation, MCP reuse, and cancellation closure.

### Phase 6C

- Provider streaming, native SSE, CLI streaming, OpenAI-compatible chat completions, and
  Python SDK support.

### Phase 6B

- Standalone runtime lifecycle, XDG state, readiness, workspace knowledge lifecycle, and
  freshness checks.

### Phase 6A

- Standalone extraction and host independence.
