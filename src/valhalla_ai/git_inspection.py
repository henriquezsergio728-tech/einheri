from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from valhalla_ai.security.workspace_paths import WorkspacePathPolicy


class GitInspectionError(RuntimeError):
    pass


class GitStatus(BaseModel):
    branch: str | None
    head_sha: str | None
    tracking_branch: str | None = None
    ahead: int = 0
    behind: int = 0
    clean: bool
    modified: list[str] = Field(default_factory=list)
    added: list[str] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)
    untracked: list[str] = Field(default_factory=list)
    truncated: bool = False


class GitDiffResult(BaseModel):
    scope: Literal["working", "staged"]
    path: str | None = None
    stat: str
    patch: str
    truncated: bool
    original_chars: int
    returned_chars: int


class GitCommit(BaseModel):
    sha: str
    short_sha: str
    author_name: str
    timestamp: str
    subject: str


class GitAdapter:
    def __init__(
        self,
        root: Path,
        policy: WorkspacePathPolicy,
        *,
        timeout_seconds: float = 5,
    ) -> None:
        self.root = root.resolve()
        self.policy = policy
        self.timeout_seconds = timeout_seconds

    def status(self, *, limit: int = 80) -> GitStatus:
        branch = self._run(["branch", "--show-current"]).strip() or None
        head_sha = self._run(["rev-parse", "HEAD"]).strip() or None
        tracking = self._run_allow_fail(
            ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"]
        )
        tracking_branch = tracking.strip() or None
        ahead = behind = 0
        if tracking_branch:
            counts = self._run_allow_fail(
                ["rev-list", "--left-right", "--count", "HEAD...@{u}"]
            ).split()
            if len(counts) == 2:
                ahead, behind = int(counts[0]), int(counts[1])
        modified: list[str] = []
        added: list[str] = []
        deleted: list[str] = []
        untracked: list[str] = []
        truncated = False
        output = self._run(["status", "--porcelain=v1", "--untracked-files=normal"])
        for line in output.splitlines():
            if len(modified) + len(added) + len(deleted) + len(untracked) >= limit:
                truncated = True
                break
            if not line:
                continue
            code = line[:2]
            path = line[3:]
            if " -> " in path:
                path = path.split(" -> ", 1)[1]
            if code == "??":
                untracked.append(path)
            elif "D" in code:
                deleted.append(path)
            elif "A" in code:
                added.append(path)
            else:
                modified.append(path)
        return GitStatus(
            branch=branch,
            head_sha=head_sha,
            tracking_branch=tracking_branch,
            ahead=ahead,
            behind=behind,
            clean=not any([modified, added, deleted, untracked]),
            modified=modified,
            added=added,
            deleted=deleted,
            untracked=untracked,
            truncated=truncated,
        )

    def diff(
        self,
        *,
        scope: Literal["working", "staged"] = "working",
        path: str | None = None,
        max_chars: int = 6000,
    ) -> GitDiffResult:
        args = ["diff", "--no-ext-diff", "--stat"]
        patch_args = ["diff", "--no-ext-diff", "--no-color"]
        if scope == "staged":
            args.append("--cached")
            patch_args.append("--cached")
        display_path = None
        if path:
            resolved = self.policy.require_readable_file(path)
            display_path = self.policy.relative_display(resolved)
            args.extend(["--", display_path])
            patch_args.extend(["--", display_path])
        stat = self._run(args)
        patch = self._run(patch_args)
        original = len(patch)
        truncated = original > max_chars
        if truncated:
            patch = patch[:max_chars]
        return GitDiffResult(
            scope=scope,
            path=display_path,
            stat=stat.strip(),
            patch=patch,
            truncated=truncated,
            original_chars=original,
            returned_chars=len(patch),
        )

    def log(self, *, limit: int = 10) -> list[GitCommit]:
        safe_limit = max(1, min(limit, 50))
        output = self._run(
            [
                "log",
                f"--max-count={safe_limit}",
                "--format=%H%x1f%h%x1f%an%x1f%aI%x1f%s",
            ]
        )
        commits = []
        for line in output.splitlines():
            parts = line.split("\x1f")
            if len(parts) != 5:
                continue
            commits.append(
                GitCommit(
                    sha=parts[0],
                    short_sha=parts[1],
                    author_name=parts[2],
                    timestamp=parts[3],
                    subject=parts[4],
                )
            )
        return commits

    def _run(self, args: list[str]) -> str:
        result = subprocess.run(
            ["git", "-C", str(self.root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
        )
        return result.stdout

    def _run_allow_fail(self, args: list[str]) -> str:
        try:
            return self._run(args)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
            return ""


def git_summary(status: GitStatus) -> dict[str, Any]:
    return status.model_dump()
