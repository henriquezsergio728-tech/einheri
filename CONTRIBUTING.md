# Contributing

Einheri accepts contributions under the MIT License. By submitting a contribution with a
Developer Certificate of Origin sign-off, you certify that you have the right to submit the
contribution under the project's MIT License.

No Contributor License Agreement is required.

## DCO Sign-Off

Developer Certificate of Origin 1.1 sign-off is required for every commit:

```bash
git commit -s
```

The sign-off adds a `Signed-off-by` line to the commit message. Contributions without DCO
sign-off may be returned for correction before review.

## Pull Requests

External contributions should use pull requests. The canonical `main` branch is
maintainer-controlled. Fork the repository or create a focused feature branch, then open a
pull request with a clear summary, motivation, tests performed, and documentation impact.

Focused PRs are preferred over unrelated multi-feature changes. Major architectural,
security, compatibility, or breaking changes should be discussed before implementation.
Behavioral changes need tests. User-facing changes need documentation. Release-significant
changes should update `CHANGELOG.md` where appropriate.

Before requesting review, run the relevant local gates:

```bash
UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff check .
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ruff format --check .
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run python -m compileall -q src
git diff --check
```

For release-impacting changes, also run:

```bash
scripts/release-check.sh
```

Do not include secrets, local databases, generated `dist/` artifacts, local model files,
caches, absolute developer paths, or unrelated formatting churn.

## Development Setup

Use a source checkout for development only:

```bash
UV_CACHE_DIR=/tmp/einheri-uv-cache uv sync --extra dev
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run ein --version
```

Focused tests are preferred while iterating:

```bash
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q tests/unit/test_phase6f_adoption.py
UV_CACHE_DIR=/tmp/einheri-uv-cache uv run pytest -q tests/unit/test_cli.py::test_cli_help_uses_current_product_terms
```

Add tests near the behavior they protect. Public documentation changes should update the
relevant file under `docs/` and, when useful, the documentation index at `docs/README.md`.
Public examples belong under `examples/` and must run as external consumers without
`PYTHONPATH` or imports from `einheri.api`, `einheri.cli`, `einheri.orchestration`, or other
server internals.

Architecture references:

- `docs/getting-started/concepts.md` for public concepts
- `docs/security/security-model.md` for approachable authority guidance
- `docs/security/trust-invariants.md` for the formal contract
- `docs/architecture/` for maintainer-level internals

## High-Risk Changes

The permanent security rule is:

```text
MODEL PROPOSES
HOST AUTHORIZES
EXECUTOR ACTS
AUDIT RECORDS
```

No contribution may weaken these invariants merely to make a feature easier.
Contributor-authored tests, prompts, or fixtures cannot redefine the trust contract. A pull
request that touches authority-sensitive behavior needs maintainer review even if its own
tests pass.

The following areas require explicit maintainer review:

- tool authority
- mutation and approval semantics
- authentication
- authorization
- MCP import, export, and grants
- cloud authorization
- workspace confinement
- privacy and redaction
- schema migrations
- backup and restore
- release security
- compatibility and security boundaries

## Review And Acceptance

Passing tests does not guarantee acceptance. Maintainers may request changes, request
additional tests, ask to split oversized PRs, reject out-of-scope changes, reject unsafe
changes, reject changes that conflict with the architecture, or close abandoned PRs after
reasonable inactivity.

Community-governance policy, including a public code of conduct and dedicated security
reporting channel, will be expanded as public contributor onboarding grows.
