from __future__ import annotations

import fnmatch
import mimetypes
from collections.abc import Iterable
from pathlib import Path

from valhalla_ai.knowledge.chunking import sha256_text
from valhalla_ai.knowledge.models import LoadedDocument

SUPPORTED_SUFFIXES = {
    ".txt",
    ".md",
    ".rst",
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".rs",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".go",
    ".java",
    ".sh",
    ".bash",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".sql",
}
SUPPORTED_NAMES = {"dockerfile", "makefile"}
FORBIDDEN_ROOTS = {
    Path("/"),
    Path.home(),
    Path("/home"),
    Path("/etc"),
}


class SourceSecurityError(ValueError):
    pass


def canonical_source_root(path: Path | str) -> Path:
    raw = Path(path).expanduser()
    if ".." in raw.parts:
        raise SourceSecurityError(f"source path may not contain parent traversal: {raw}")
    try:
        resolved = raw.resolve(strict=True)
    except FileNotFoundError as exc:
        raise SourceSecurityError(f"source path does not exist: {raw}") from exc
    if resolved in FORBIDDEN_ROOTS:
        raise SourceSecurityError(f"refusing to index unrestricted root: {resolved}")
    if not resolved.is_dir() and not resolved.is_file():
        raise SourceSecurityError(f"source path is not a file or directory: {resolved}")
    return resolved


def discover_documents(
    source_path: Path | str,
    *,
    ignore_patterns: Iterable[str],
    secret_patterns: Iterable[str],
) -> tuple[Path, list[LoadedDocument], dict[str, int]]:
    root = canonical_source_root(source_path)
    paths = [root] if root.is_file() else sorted(root.rglob("*"))
    counts = {
        "files_discovered": 0,
        "files_skipped": 0,
        "binary_files_skipped": 0,
        "secret_files_skipped": 0,
        "errors": 0,
    }
    documents: list[LoadedDocument] = []
    for path in paths:
        try:
            if path.is_dir():
                continue
            counts["files_discovered"] += 1
            resolved = path.resolve(strict=True)
            if not _is_relative_to(resolved, root if root.is_dir() else root.parent):
                counts["files_skipped"] += 1
                continue
            relative_path = (
                resolved.relative_to(root).as_posix() if root.is_dir() else resolved.name
            )
            if _ignored(relative_path, path.name, ignore_patterns):
                counts["files_skipped"] += 1
                continue
            if _ignored(relative_path, path.name, secret_patterns):
                counts["secret_files_skipped"] += 1
                continue
            if not _supported(path):
                counts["files_skipped"] += 1
                continue
            raw = resolved.read_bytes()
            if _looks_binary(raw):
                counts["binary_files_skipped"] += 1
                continue
            text = raw.decode("utf-8")
            documents.append(
                LoadedDocument(
                    path=resolved,
                    relative_path=relative_path,
                    text=text,
                    media_type=_media_type(path),
                    language=_language(path),
                    content_hash=sha256_text(text),
                    size_bytes=len(raw),
                )
            )
        except (OSError, UnicodeDecodeError):
            counts["errors"] += 1
    return root, documents, counts


def _ignored(relative_path: str, name: str, patterns: Iterable[str]) -> bool:
    parts = relative_path.split("/")
    for pattern in patterns:
        if any(fnmatch.fnmatch(part, pattern) for part in parts):
            return True
        if fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(relative_path, pattern):
            return True
    return False


def _supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_SUFFIXES or path.name.lower() in SUPPORTED_NAMES


def _looks_binary(raw: bytes) -> bool:
    if b"\x00" in raw[:4096]:
        return True
    if not raw:
        return False
    sample = raw[:4096]
    control = sum(1 for byte in sample if byte < 9 or 14 <= byte < 32)
    return control / len(sample) > 0.20


def _media_type(path: Path) -> str:
    detected, _ = mimetypes.guess_type(path.name)
    return detected or "text/plain"


def _language(path: Path) -> str | None:
    suffix = path.suffix.lower().lstrip(".")
    if suffix:
        return {"yml": "yaml", "bash": "sh"}.get(suffix, suffix)
    name = path.name.lower()
    if name == "dockerfile":
        return "dockerfile"
    if name == "makefile":
        return "makefile"
    return None


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False
