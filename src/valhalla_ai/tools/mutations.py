from __future__ import annotations

import difflib
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from valhalla_ai.config import Settings
from valhalla_ai.security.workspace_paths import WorkspacePathPolicy, looks_binary
from valhalla_ai.tools.models import MutationPreview, ToolExecutionContext


class PatchOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_text: str = Field(min_length=1, max_length=8000)
    replacement_text: str = Field(max_length=8000)


class WorkspacePatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    operations: list[PatchOperation] = Field(min_length=1, max_length=8)

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        clean = value.strip()
        candidate = Path(clean)
        if not clean or clean == "/" or candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("workspace path must be relative and contained")
        return clean


def invocation_hash(tool_name: str, arguments: dict[str, Any]) -> str:
    encoded = json.dumps(
        {"tool": tool_name, "arguments": arguments},
        sort_keys=True,
        separators=(",", ":"),
    )
    return _sha256_text(encoded)


async def preview_workspace_patch(
    settings: Settings,
    args: WorkspacePatchInput,
    context: ToolExecutionContext,
) -> MutationPreview:
    assert context.workspace is not None
    assert context.workspace_root is not None
    policy = _policy(settings, context.workspace_root)
    path = policy.require_readable_file(args.path)
    before = _read_text_file(path)
    after = _apply_operations(before, args.operations)
    before_hash = _sha256_text(before)
    after_hash = _sha256_text(after)
    diff = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{policy.relative_display(path)}",
            tofile=f"b/{policy.relative_display(path)}",
        )
    )
    added = sum(
        1 for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    removed = sum(
        1 for line in diff.splitlines() if line.startswith("-") and not line.startswith("---")
    )
    inv_hash = invocation_hash("workspace.patch", args.model_dump())
    precondition_hash = _sha256_text(f"{policy.relative_display(path)}:{before_hash}")
    preview_hash = _sha256_text(
        json.dumps(
            {
                "path": policy.relative_display(path),
                "before": before_hash,
                "after": after_hash,
                "invocation": inv_hash,
                "precondition": precondition_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    return MutationPreview(
        preview_id=str(uuid4()),
        tool_name="workspace.patch",
        workspace_id=context.workspace.workspace_id,
        path=policy.relative_display(path),
        before_sha256=before_hash,
        after_sha256=after_hash,
        invocation_hash=inv_hash,
        preview_hash=preview_hash,
        precondition_hash=precondition_hash,
        added_lines=added,
        removed_lines=removed,
        diff=diff[: settings.tools.result_max_chars],
        metadata={
            "operation_count": len(args.operations),
            "diff_truncated": len(diff) > settings.tools.result_max_chars,
        },
    )


async def apply_workspace_patch(
    settings: Settings,
    args: WorkspacePatchInput,
    context: ToolExecutionContext,
    preview: MutationPreview,
) -> dict[str, Any]:
    assert context.workspace_root is not None
    policy = _policy(settings, context.workspace_root)
    path = policy.require_readable_file(args.path)
    before = _read_text_file(path)
    if _sha256_text(before) != preview.before_sha256:
        raise MutationPreconditionError("workspace file changed after preview")
    after = _apply_operations(before, args.operations)
    if _sha256_text(after) != preview.after_sha256:
        raise MutationPreconditionError("patch no longer produces approved content")
    _atomic_write_text(path, after)
    verified = _read_text_file(path)
    if _sha256_text(verified) != preview.after_sha256:
        raise MutationPreconditionError("postcondition hash mismatch")
    return {
        "path": preview.path,
        "before_sha256": preview.before_sha256,
        "after_sha256": preview.after_sha256,
        "added_lines": preview.added_lines,
        "removed_lines": preview.removed_lines,
    }


class MutationPreconditionError(RuntimeError):
    pass


def _policy(settings: Settings, root: Path) -> WorkspacePathPolicy:
    return WorkspacePathPolicy.from_patterns(
        root,
        ignore_patterns=settings.knowledge.ignore_patterns,
        secret_patterns=settings.knowledge.secret_patterns,
    )


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    if looks_binary(raw):
        raise ValueError("workspace file appears to be binary")
    return raw.decode("utf-8")


def _apply_operations(before: str, operations: list[PatchOperation]) -> str:
    after = before
    for operation in operations:
        count = after.count(operation.expected_text)
        if count == 0:
            raise ValueError("expected text was not found")
        if count > 1:
            raise ValueError("expected text is ambiguous")
        after = after.replace(operation.expected_text, operation.replacement_text, 1)
    if after == before:
        raise ValueError("patch does not change file")
    return after


def _atomic_write_text(path: Path, content: str) -> None:
    stat = path.stat()
    directory = path.parent
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=directory)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, stat.st_mode & 0o777)
        os.replace(tmp_path, path)
        dir_fd = os.open(directory, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        finally:
            raise


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
