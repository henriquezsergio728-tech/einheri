# Distribution

Einheri is distributed as a Python package with the `ein` console entrypoint. User installs
must run from the installed wheel and XDG state, not from a source checkout.

Release artifacts are built into `dist/` with:

```bash
uv build
uv run python -m einheri.release --dist dist --commit "$(git rev-parse HEAD)"
```

The expected local release directory contains wheel, sdist, `SHA256SUMS`,
`einheri-sbom.cdx.json`, and `release-manifest.json`.

Normal user installation should use a wheel:

```bash
uv tool install dist/einheri-*.whl
```

Development installation may still use:

```bash
uv sync --extra dev
uv run ein --help
```

The package must not require `tests/`, `scripts/`, `.git`, temporary databases, user config,
or sibling project paths at runtime.
