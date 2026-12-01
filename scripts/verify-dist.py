"""Verify Einheri wheel and sdist artifacts before upload or release.

Usage: python scripts/verify-dist.py [DIST_DIR]

Uses only the standard library. Checks names and versions against pyproject.toml,
required package metadata, required files, and the absence of local state, caches,
secrets, tests, and model artifacts.
"""

from __future__ import annotations

import sys
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_SUFFIXES = (
    ".pyc",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".gguf",
    ".safetensors",
    ".whl",
)
FORBIDDEN_PARTS = {
    "__pycache__",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    ".git",
    ".github",
    "tests",
    "dist",
}
FORBIDDEN_NAMES = {".env", "litellm.config.yaml"}


def main(argv: list[str]) -> int:
    dist = Path(argv[1]) if len(argv) > 1 else ROOT / "dist"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    name = project["name"]
    version = project["version"]
    errors: list[str] = []

    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    expected_wheel = f"{name}-{version}-py3-none-any.whl"
    expected_sdist = f"{name}-{version}.tar.gz"
    if [path.name for path in wheels] != [expected_wheel]:
        errors.append(f"expected exactly {expected_wheel}, found {[p.name for p in wheels]}")
    if [path.name for path in sdists] != [expected_sdist]:
        errors.append(f"expected exactly {expected_sdist}, found {[p.name for p in sdists]}")
    if errors:
        return _report(errors)

    errors.extend(_check_wheel(wheels[0], name, version, project))
    errors.extend(_check_sdist(sdists[0], name, version))
    return _report(errors)


def _check_wheel(path: Path, name: str, version: str, project: dict) -> list[str]:
    errors: list[str] = []
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        dist_info = f"{name}-{version}.dist-info"
        for required in (
            f"{name}/__init__.py",
            f"{name}/cli/main.py",
            f"{dist_info}/METADATA",
            f"{dist_info}/entry_points.txt",
            f"{dist_info}/licenses/LICENSE",
        ):
            if required not in members:
                errors.append(f"wheel is missing {required}")
        errors.extend(_forbidden(path.name, members))
        if f"{dist_info}/METADATA" in members:
            metadata = Parser().parsestr(archive.read(f"{dist_info}/METADATA").decode())
            expected = {
                "Name": name,
                "Version": version,
                "License-Expression": project["license"],
                "Requires-Python": project["requires-python"],
                "Summary": project["description"],
            }
            for field, value in expected.items():
                if metadata.get(field) != value:
                    errors.append(f"wheel METADATA {field}={metadata.get(field)!r}, want {value!r}")
            if not (metadata.get_payload() or "").strip():
                errors.append("wheel METADATA has no long description (README)")
        if f"{dist_info}/entry_points.txt" in members:
            entry_points = archive.read(f"{dist_info}/entry_points.txt").decode()
            for script, target in project.get("scripts", {}).items():
                if f"{script} = {target}" not in entry_points:
                    errors.append(f"wheel entry point missing: {script} = {target}")
    return errors


def _check_sdist(path: Path, name: str, version: str) -> list[str]:
    errors: list[str] = []
    prefix = f"{name}-{version}/"
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getnames()
    for member in members:
        if not (member == prefix.rstrip("/") or member.startswith(prefix)):
            errors.append(f"sdist member outside {prefix}: {member}")
    relative = [member[len(prefix) :] for member in members if member.startswith(prefix)]
    for required in (
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "PKG-INFO",
        "src/einheri/__init__.py",
    ):
        if required not in relative:
            errors.append(f"sdist is missing {required}")
    errors.extend(_forbidden(path.name, relative))
    return errors


def _forbidden(artifact: str, members: list[str]) -> list[str]:
    errors = []
    for member in members:
        pure = PurePosixPath(member)
        if (
            member.endswith(FORBIDDEN_SUFFIXES)
            or FORBIDDEN_PARTS.intersection(pure.parts)
            or pure.name in FORBIDDEN_NAMES
            or (pure.name.startswith(".env") and pure.name != ".env.example")
        ):
            errors.append(f"{artifact} contains forbidden path: {member}")
    return errors


def _report(errors: list[str]) -> int:
    if errors:
        for error in errors:
            print(f"verify-dist: {error}", file=sys.stderr)
        return 1
    print("verify-dist: wheel and sdist OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
