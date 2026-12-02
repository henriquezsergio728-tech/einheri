# Release Process

Einheri releases are cut by a maintainer from `main`, through a version tag. Automation
builds and verifies the artifacts and creates a **draft** GitHub Release. A maintainer
reviews the draft and publishes it by hand.

Releases do not publish to PyPI or push container images. Those channels are undecided
(see `TODO.md` `P2-07`).

## Local Validation

Before tagging, run the full local gate from a clean worktree:

```bash
scripts/release-check.sh
```

The script runs the same quality gates as CI, then:

1. Builds the wheel and sdist with `uv build`.
2. Verifies artifact names, metadata, entry points, and contents with
   `scripts/verify-dist.py`.
3. Generates `SHA256SUMS`, `einheri-sbom.cdx.json` (CycloneDX), and
   `release-manifest.json` (version, commit, dirty flag, schema version, checksums) with
   `python -m einheri.release`.

For a full manual acceptance of the built wheel, also:

1. Install the wheel into a fresh environment outside the repository.
2. Run installed smoke checks with temporary XDG roots.
3. Audit artifacts for secrets, local paths, and sibling project references.

See [external consumer acceptance](external-consumer-acceptance.md).

## Cutting a Release

1. Confirm `version` in `pyproject.toml` and the fallback in `src/einheri/version.py` are
   the intended release version, for example `0.1.1`.
2. In `CHANGELOG.md`, rename or copy the "Unreleased" content into a section headed
   `## 0.1.1` (optionally `## 0.1.1 - YYYY-MM-DD`). The release workflow uses this section
   as the release notes and fails if it is missing or empty.
3. Commit with sign-off and merge to `main` through the normal pull request flow.
4. Create an annotated tag on that `main` commit and push it:

   ```bash
   git switch main
   git pull --ff-only origin main
   python scripts/check-release-tag.py v0.1.1
   git tag -a v0.1.1 -m "Einheri 0.1.1"
   git push origin v0.1.1
   ```

5. Watch the **Release** workflow in GitHub Actions. It:
   - checks that the tag is `v<version>`, matches `pyproject.toml`, `version.py`, and a
     non-empty `CHANGELOG.md` section, and points to a commit reachable from `main`
   - reruns the full CI workflow (quality on Python 3.12 and 3.13, plus build)
   - builds the wheel and sdist, verifies them, and generates checksums, SBOM, and manifest
   - creates a **draft** GitHub Release with all artifacts. Versions below `1.0.0` and
     `a`/`b`/`rc` versions are marked as prereleases. An existing release for the tag is
     never modified.
6. Review the draft: download the artifacts, run `sha256sum -c SHA256SUMS`, install the
   wheel with `uv tool install`, and run `ein --version` and `ein doctor`.
7. Publish the draft in the GitHub UI. Announcements need separate maintainer approval.

Release tags are immutable. The `tags-immutable` ruleset has no bypass, so a pushed `v*`
tag cannot be deleted or moved, even by an admin. Run `scripts/check-release-tag.py` and
make sure `main` CI is green **before** pushing the tag. If the release workflow fails
after the tag is pushed, fix the problem on `main`, bump the patch version (for example
from `0.1.1` to `0.1.2`), add its changelog section, and tag that version.

Historical milestone tags (`einheri-phase6a` … `einheri-phase6f`) do not match `v*` and
never trigger the release workflow.

## GitHub Configuration

- The workflow uses only the job-scoped `GITHUB_TOKEN`. No repository secrets are needed.
- Only the final `publish` job has `contents: write`. All other jobs are read-only.
- The `publish` job runs in the `release` environment, which is restricted to `v*` tags.
  It currently has no required reviewers. Add reviewers to require explicit approval
  before the draft is created.
- Protect `v*` tags with a tag ruleset so only maintainers can create them. See
  [GitHub publication](github-publication.md).

## Upgrade and Rollback

Upgrade means installing a newer wheel over compatible state. Take a backup before applying
migrations. Rollback after a schema migration means restoring the pre-upgrade backup and
installing the older wheel; binary downgrade alone is not promised safe.
