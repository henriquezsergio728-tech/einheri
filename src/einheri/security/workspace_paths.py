from __future__ import annotations

import fnmatch
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


class WorkspacePathError(ValueError):
    pass


@dataclass(frozen=True)
class WorkspacePathPolicy:
    root: Path
    ignore_patterns: tuple[str, ...]
    secret_patterns: tuple[str, ...]

    @classmethod
    def from_patterns(
        cls,
        root: Path | str,
        *,
        ignore_patterns: Iterable[str],
        secret_patterns: Iterable[str],
    ) -> WorkspacePathPolicy:
        return cls(
            root=Path(root).resolve(),
            ignore_patterns=tuple(ignore_patterns),
            secret_patterns=tuple(secret_patterns),
        )

    def resolve_relative(self, value: str) -> Path:
        raw = value.strip() or "."
        if raw == "/":
            raise WorkspacePathError("workspace path may not be /")
        candidate = Path(raw)
        if candidate.is_absolute():
            raise WorkspacePathError("workspace path must be relative")
        if ".." in candidate.parts:
            raise WorkspacePathError("workspace path may not contain parent traversal")
        raw_path = self.root / candidate
        if contains_symlink(raw_path, self.root):
            raise WorkspacePathError("workspace path may not traverse symlinks")
        resolved = (self.root / candidate).resolve()
        if not is_relative_to(resolved, self.root):
            raise WorkspacePathError("workspace path escapes workspace root")
        return resolved

    def relative_display(self, path: Path) -> str:
        resolved = path.resolve()
        if not is_relative_to(resolved, self.root):
            raise WorkspacePathError("workspace path escapes workspace root")
        return "." if resolved == self.root else resolved.relative_to(self.root).as_posix()

    def classify(self, path: Path) -> str:
        try:
            relative = self.relative_display(path)
        except WorkspacePathError:
            return "escape"
        name = path.name
        if path_is_ignored(relative, name, self.ignore_patterns):
            return "ignored"
        if path_is_ignored(relative, name, self.secret_patterns):
            return "sensitive"
        return "allowed"

    def require_readable_file(self, value: str) -> Path:
        path = self.resolve_relative(value)
        if not path.exists():
            raise WorkspacePathError("workspace path does not exist")
        if not path.is_file():
            raise WorkspacePathError("workspace path must be a file")
        if self.classify(path) != "allowed":
            raise WorkspacePathError("workspace path is not allowed")
        return path


def path_is_ignored(relative_path: str, name: str, patterns: Iterable[str]) -> bool:
    parts = relative_path.split("/")
    for pattern in patterns:
        if any(fnmatch.fnmatch(part, pattern) for part in parts):
            return True
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(relative_path, pattern):
            return True
    return False


def is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def contains_symlink(path: Path, root: Path) -> bool:
    try:
        relative_parts = path.relative_to(root).parts
    except ValueError:
        return True
    current = root
    for part in relative_parts:
        current = current / part
        if current.is_symlink():
            return True
        if not current.exists():
            break
    return False


def looks_binary(raw: bytes) -> bool:
    if b"\x00" in raw[:4096]:
        return True
    if not raw:
        return False
    sample = raw[:4096]
    control = sum(1 for byte in sample if byte < 9 or 14 <= byte < 32)
    return control / len(sample) > 0.20
