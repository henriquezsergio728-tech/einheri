# Release Process

Phase 6E release construction is local and does not tag, push, publish to PyPI, or announce
public beta.

Recommended validation:

```bash
scripts/release-check.sh
```

Manual sequence:

1. Verify a clean worktree and expected tag.
2. Run tests and static gates.
3. Build wheel and sdist with `uv build`.
4. Generate checksums, SBOM, and manifest.
5. Install the wheel into a fresh environment outside the repository.
6. Run installed smoke checks with temporary XDG roots.
7. Audit artifacts for secrets, local paths, and sibling project references.

Upgrade means installing a newer wheel over compatible state. Take a backup before applying
migrations. Rollback after a schema migration means restoring the pre-upgrade backup and
installing the older wheel; binary downgrade alone is not promised safe.
