from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from valhalla_ai.storage.database import connect, initialize
from valhalla_ai.storage.knowledge import KnowledgeRepository


@dataclass(frozen=True)
class Workspace:
    workspace_id: str
    name: str
    canonical_root: str
    collection_id: str
    created_at: str
    updated_at: str
    last_indexed_at: str | None
    last_completed_index_run_id: str | None
    metadata: dict[str, Any]


@dataclass(frozen=True)
class WorkspaceIndexRun:
    run_id: str
    workspace_id: str
    started_at: str
    finished_at: str | None
    status: str
    files_discovered: int
    files_processed: int
    files_unchanged: int
    files_changed: int
    files_skipped: int
    documents_indexed: int
    documents_deleted: int
    chunks_created: int
    embedding_batches: int
    error_code: str | None
    error_summary: str | None
    metadata: dict[str, Any]
    created_at: str
    updated_at: str


class WorkspaceRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def create_workspace(
        self,
        *,
        name: str,
        canonical_root: Path | str,
        collection_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> Workspace:
        root = _canonical(canonical_root)
        now = _now()
        workspace_id = _stable_id("workspace", root)
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO ai_workspaces (
                  workspace_id, name, canonical_root, collection_id, created_at, updated_at,
                  metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_root) DO UPDATE SET
                  updated_at = excluded.updated_at
                """,
                (
                    workspace_id,
                    name,
                    root,
                    collection_id,
                    now,
                    now,
                    json.dumps(metadata or {}, sort_keys=True, separators=(",", ":")),
                ),
            )
        return self.get_workspace(root)

    def list_workspaces(self) -> list[Workspace]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT workspace_id, name, canonical_root, collection_id, created_at, updated_at,
                       last_indexed_at, last_completed_index_run_id, metadata_json
                FROM ai_workspaces
                ORDER BY name ASC
                """
            ).fetchall()
        return [_workspace(row) for row in rows]

    def get_workspace(self, workspace: str) -> Workspace:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT workspace_id, name, canonical_root, collection_id, created_at, updated_at,
                       last_indexed_at, last_completed_index_run_id, metadata_json
                FROM ai_workspaces
                WHERE workspace_id = ? OR name = ? OR canonical_root = ?
                """,
                (workspace, workspace, _canonical(workspace)),
            ).fetchone()
        if row is None:
            raise KeyError(workspace)
        return _workspace(row)

    def remove_workspace(self, workspace: str, *, delete_knowledge: bool = False) -> Workspace:
        item = self.get_workspace(workspace)
        with connect(self.database_path) as connection:
            connection.execute(
                "DELETE FROM ai_workspaces WHERE workspace_id = ?",
                (item.workspace_id,),
            )
        if delete_knowledge:
            KnowledgeRepository(self.database_path).delete_collection(item.collection_id)
        return item

    def resolve(self, path: Path | str) -> Workspace | None:
        candidate = Path(_canonical(path))
        matches = []
        for workspace in self.list_workspaces():
            root = Path(workspace.canonical_root)
            if candidate == root or root in candidate.parents:
                matches.append(workspace)
        if not matches:
            return None
        return max(matches, key=lambda workspace: len(Path(workspace.canonical_root).parts))

    def start_run(self, workspace_id: str) -> WorkspaceIndexRun:
        self.mark_stale_running_interrupted(workspace_id)
        now = _now()
        run_id = _stable_id("workspace-index-run", workspace_id, now)
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO ai_workspace_index_runs (
                  run_id, workspace_id, started_at, status, created_at, updated_at
                )
                VALUES (?, ?, ?, 'running', ?, ?)
                """,
                (run_id, workspace_id, now, now, now),
            )
        return self.get_run(run_id)

    def update_run(self, run_id: str, **fields: Any) -> WorkspaceIndexRun:
        if not fields:
            return self.get_run(run_id)
        fields["updated_at"] = _now()
        assignments = ", ".join(f"{key} = ?" for key in fields)
        with connect(self.database_path) as connection:
            connection.execute(
                f"UPDATE ai_workspace_index_runs SET {assignments} WHERE run_id = ?",
                (*fields.values(), run_id),
            )
        return self.get_run(run_id)

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        result: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_summary: str | None = None,
    ) -> WorkspaceIndexRun:
        result = result or {}
        now = _now()
        fields = {
            "finished_at": now,
            "status": status,
            "files_discovered": int(result.get("files_discovered", 0)),
            "files_processed": int(result.get("files_processed", 0)),
            "files_unchanged": int(result.get("files_unchanged", 0)),
            "files_changed": int(result.get("files_changed", 0)),
            "files_skipped": int(result.get("files_skipped", 0)),
            "documents_indexed": int(result.get("documents_indexed", 0)),
            "documents_deleted": int(result.get("documents_deleted", 0)),
            "chunks_created": int(result.get("chunks_created", 0)),
            "embedding_batches": int(result.get("embedding_batches", 0)),
            "error_code": error_code,
            "error_summary": error_summary,
            "updated_at": now,
        }
        with connect(self.database_path) as connection:
            assignments = ", ".join(f"{key} = ?" for key in fields)
            connection.execute(
                f"UPDATE ai_workspace_index_runs SET {assignments} WHERE run_id = ?",
                (*fields.values(), run_id),
            )
            run = connection.execute(
                "SELECT workspace_id FROM ai_workspace_index_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if status == "completed" and run is not None:
                connection.execute(
                    """
                    UPDATE ai_workspaces
                    SET last_indexed_at = ?, last_completed_index_run_id = ?, updated_at = ?
                    WHERE workspace_id = ?
                    """,
                    (now, run_id, now, run["workspace_id"]),
                )
        return self.get_run(run_id)

    def mark_stale_running_interrupted(self, workspace_id: str | None = None) -> int:
        now = _now()
        params: tuple[Any, ...]
        clause = "status = 'running' AND finished_at IS NULL"
        if workspace_id is not None:
            clause += " AND workspace_id = ?"
            params = (now, now, workspace_id)
        else:
            params = (now, now)
        with connect(self.database_path) as connection:
            cursor = connection.execute(
                f"""
                UPDATE ai_workspace_index_runs
                SET status = 'interrupted', finished_at = ?, updated_at = ?,
                    error_code = 'INTERRUPTED',
                    error_summary = 'Previous indexing run did not finish cleanly.'
                WHERE {clause}
                """,
                params,
            )
            return cursor.rowcount

    def get_run(self, run_id: str) -> WorkspaceIndexRun:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT run_id, workspace_id, started_at, finished_at, status,
                       files_discovered, files_processed, files_unchanged, files_changed,
                       files_skipped, documents_indexed, documents_deleted, chunks_created,
                       embedding_batches, error_code, error_summary, metadata_json, created_at,
                       updated_at
                FROM ai_workspace_index_runs
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            raise KeyError(run_id)
        return _run(row)

    def last_run(self, workspace_id: str) -> WorkspaceIndexRun | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT run_id, workspace_id, started_at, finished_at, status,
                       files_discovered, files_processed, files_unchanged, files_changed,
                       files_skipped, documents_indexed, documents_deleted, chunks_created,
                       embedding_batches, error_code, error_summary, metadata_json, created_at,
                       updated_at
                FROM ai_workspace_index_runs
                WHERE workspace_id = ?
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (workspace_id,),
            ).fetchone()
        return _run(row) if row else None

    def status(self, workspace: str) -> dict[str, Any]:
        item = self.get_workspace(workspace)
        knowledge = KnowledgeRepository(self.database_path).status(item.collection_id)
        last_run = self.last_run(item.workspace_id)
        return {
            "workspace": _workspace_public(item),
            "knowledge": knowledge,
            "last_run": _run_public(last_run) if last_run else None,
            "last_completed_index_run_id": item.last_completed_index_run_id,
            "last_indexed_at": item.last_indexed_at,
        }


def _workspace(row) -> Workspace:
    return Workspace(
        workspace_id=row["workspace_id"],
        name=row["name"],
        canonical_root=row["canonical_root"],
        collection_id=row["collection_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_indexed_at=row["last_indexed_at"],
        last_completed_index_run_id=row["last_completed_index_run_id"],
        metadata=json.loads(row["metadata_json"] or "{}"),
    )


def _run(row) -> WorkspaceIndexRun:
    return WorkspaceIndexRun(
        run_id=row["run_id"],
        workspace_id=row["workspace_id"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        status=row["status"],
        files_discovered=row["files_discovered"],
        files_processed=row["files_processed"],
        files_unchanged=row["files_unchanged"],
        files_changed=row["files_changed"],
        files_skipped=row["files_skipped"],
        documents_indexed=row["documents_indexed"],
        documents_deleted=row["documents_deleted"],
        chunks_created=row["chunks_created"],
        embedding_batches=row["embedding_batches"],
        error_code=row["error_code"],
        error_summary=row["error_summary"],
        metadata=json.loads(row["metadata_json"] or "{}"),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _workspace_public(item: Workspace) -> dict[str, Any]:
    return {
        "workspace_id": item.workspace_id,
        "name": item.name,
        "canonical_root": item.canonical_root,
        "collection_id": item.collection_id,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
        "last_indexed_at": item.last_indexed_at,
        "last_completed_index_run_id": item.last_completed_index_run_id,
        "metadata": item.metadata,
    }


def _run_public(run: WorkspaceIndexRun | None) -> dict[str, Any] | None:
    if run is None:
        return None
    return {
        "run_id": run.run_id,
        "workspace_id": run.workspace_id,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "status": run.status,
        "files_discovered": run.files_discovered,
        "files_processed": run.files_processed,
        "files_unchanged": run.files_unchanged,
        "files_changed": run.files_changed,
        "files_skipped": run.files_skipped,
        "documents_indexed": run.documents_indexed,
        "documents_deleted": run.documents_deleted,
        "chunks_created": run.chunks_created,
        "embedding_batches": run.embedding_batches,
        "error_code": run.error_code,
        "error_summary": run.error_summary,
        "metadata": run.metadata,
        "created_at": run.created_at,
        "updated_at": run.updated_at,
    }


def _canonical(path: Path | str) -> str:
    return Path(path).expanduser().resolve().as_posix()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _stable_id(*parts: str) -> str:
    import hashlib

    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
