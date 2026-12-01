"""Validate a release tag against package metadata and extract release notes.

Usage: python scripts/check-release-tag.py TAG [--notes-out PATH] [--github-output PATH]

The tag must be `v<version>` where <version> equals `project.version` in pyproject.toml
and the fallback in src/einheri/version.py. CHANGELOG.md must contain a section headed
`## <version>` (optionally followed by ` - YYYY-MM-DD`); its body becomes the release
notes. Versions below 1.0.0 or with an a/b/rc suffix are marked as prereleases.

Uses only the standard library.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG_PATTERN = re.compile(r"^v(?P<version>(?P<major>\d+)\.\d+\.\d+(?P<pre>(?:a|b|rc)\d+)?)$")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tag")
    parser.add_argument("--notes-out", type=Path)
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)

    errors: list[str] = []
    match = TAG_PATTERN.match(args.tag)
    if not match:
        return _fail([f"tag {args.tag!r} does not match v<major>.<minor>.<patch>[a|b|rcN]"])
    version = match.group("version")

    project_version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    if project_version != version:
        errors.append(f"tag version {version} != pyproject.toml version {project_version}")

    fallback = re.search(
        r'return "([^"]+)"', (ROOT / "src/einheri/version.py").read_text(encoding="utf-8")
    )
    if not fallback or fallback.group(1) != version:
        found = fallback.group(1) if fallback else None
        errors.append(f"tag version {version} != src/einheri/version.py fallback {found}")

    notes = changelog_section(
        (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
        version,
    )
    if notes is None:
        errors.append(f"CHANGELOG.md has no '## {version}' section")
    elif not notes.strip():
        errors.append(f"CHANGELOG.md section '## {version}' is empty")

    if errors:
        return _fail(errors)

    prerelease = match.group("major") == "0" or bool(match.group("pre"))
    if args.notes_out:
        args.notes_out.write_text(notes.strip() + "\n", encoding="utf-8")
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as handle:
            handle.write(f"version={version}\n")
            handle.write(f"prerelease={'true' if prerelease else 'false'}\n")
    print(f"check-release-tag: {args.tag} matches version {version} (prerelease={prerelease})")
    return 0


def changelog_section(text: str, version: str) -> str | None:
    heading = re.compile(rf"^## \[?{re.escape(version)}\]?(?:\s+-\s+\S.*)?$")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if heading.match(line.strip()):
            body: list[str] = []
            for following in lines[index + 1 :]:
                if following.startswith("## "):
                    break
                body.append(following)
            return "\n".join(body)
    return None


def _fail(errors: list[str]) -> int:
    for error in errors:
        print(f"check-release-tag: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
