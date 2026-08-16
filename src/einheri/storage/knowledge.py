from __future__ import annotations

import json
import math
import sqlite3
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from einheri.knowledge.models import Collection, LoadedDocument, SearchResult, TextChunk
from einheri.storage.database import connect, initialize


class KnowledgeRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def create_collection(self, name: str, description: str | None = None) -> Collection:
        now = _now()
        collection_id = _stable_id("collection", name.strip().lower())
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO knowledge_collections (
                  collection_id, name, description, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                  description = excluded.description,
                  updated_at = excluded.updated_at
                """,
                (collection_id, name, description, now, now),
            )
        return self.get_collection(name)

    def list_collections(self) -> list[Collection]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT collection_id, name, description, created_at, updated_at
                FROM knowledge_collections
                ORDER BY name ASC
                """
            ).fetchall()
        return [_collection(row) for row in rows]

    def get_collection(self, collection: str) -> Collection:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT collection_id, name, description, created_at, updated_at
                FROM knowledge_collections
                WHERE collection_id = ? OR name = ?
                """,
                (collection, collection),
            ).fetchone()
        if row is None:
            raise KeyError(collection)
        return _collection(row)

    def delete_collection(self, collection: str) -> None:
        item = self.get_collection(collection)
        with connect(self.database_path) as connection:
            chunk_ids = [
                row["chunk_id"]
                for row in connection.execute(
                    "SELECT chunk_id FROM knowledge_chunks WHERE collection_id = ?",
                    (item.collection_id,),
                ).fetchall()
            ]
            _delete_fts(connection, chunk_ids)
            connection.execute(
                "DELETE FROM knowledge_collections WHERE collection_id = ?",
                (item.collection_id,),
            )

    def status(self, collection: str) -> dict[str, Any]:
        item = self.get_collection(collection)
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT
                  COUNT(DISTINCT s.source_id) AS sources,
                  COUNT(DISTINCT d.document_id) AS documents,
                  COUNT(c.chunk_id) AS chunks,
                  MAX(d.indexed_at) AS last_indexed_at,
                  MAX(c.embedding_dimension) AS embedding_dimension
                FROM knowledge_sources s
                LEFT JOIN knowledge_documents d ON d.source_id = s.source_id
                LEFT JOIN knowledge_chunks c ON c.document_id = d.document_id
                WHERE s.collection_id = ?
                """,
                (item.collection_id,),
            ).fetchone()
        return {
            "collection_id": item.collection_id,
            "name": item.name,
            "description": item.description,
            "sources": row["sources"] or 0,
            "documents": row["documents"] or 0,
            "chunks": row["chunks"] or 0,
            "last_indexed_at": row["last_indexed_at"],
            "embedding_dimension": row["embedding_dimension"],
        }

    def source_status(self, collection_id: str, path: Path) -> dict[str, Any]:
        canonical_uri = path.expanduser().resolve().as_posix()
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT s.source_id, s.canonical_uri, s.display_name, s.content_hash,
                       s.indexed_at, s.missing, COUNT(c.chunk_id) AS chunks
                FROM knowledge_sources s
                LEFT JOIN knowledge_chunks c ON c.source_id = s.source_id
                WHERE s.collection_id = ? AND s.canonical_uri = ?
                GROUP BY s.source_id
                """,
                (collection_id, canonical_uri),
            ).fetchone()
        if row is None:
            return {
                "indexed": False,
                "path": canonical_uri,
                "source_id": None,
                "display_name": None,
                "indexed_at": None,
                "missing": False,
                "chunks": 0,
            }
        return {
            "indexed": True,
            "path": row["canonical_uri"],
            "source_id": row["source_id"],
            "display_name": row["display_name"],
            "indexed_at": row["indexed_at"],
            "missing": bool(row["missing"]),
            "chunks": row["chunks"] or 0,
        }

    def embedding_dimension(self, collection_id: str) -> int | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT embedding_dimension
                FROM knowledge_chunks
                WHERE collection_id = ?
                LIMIT 1
                """,
                (collection_id,),
            ).fetchone()
        return row["embedding_dimension"] if row else None

    def source_hash(self, collection_id: str, canonical_uri: str) -> str | None:
        with connect(self.database_path) as connection:
            row = connection.execute(
                """
                SELECT content_hash FROM knowledge_sources
                WHERE collection_id = ? AND canonical_uri = ? AND missing = 0
                """,
                (collection_id, canonical_uri),
            ).fetchone()
        return row["content_hash"] if row else None

    def known_source_uris(self, collection_id: str) -> set[str]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                "SELECT canonical_uri FROM knowledge_sources WHERE collection_id = ?",
                (collection_id,),
            ).fetchall()
        return {row["canonical_uri"] for row in rows}

    def source_hashes(self, collection_id: str) -> dict[str, dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT canonical_uri, display_name, content_hash, indexed_at, metadata_json
                FROM knowledge_sources
                WHERE collection_id = ? AND missing = 0
                """,
                (collection_id,),
            ).fetchall()
        return {
            row["canonical_uri"]: {
                "display_name": row["display_name"],
                "content_hash": row["content_hash"],
                "indexed_at": row["indexed_at"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
            }
            for row in rows
        }

    def source_roots(self, collection_id: str) -> list[str]:
        roots = []
        for source in self.source_hashes(collection_id).values():
            root = source["metadata"].get("root")
            if isinstance(root, str) and root not in roots:
                roots.append(root)
        return roots

    def mark_sources_missing(self, collection_id: str, canonical_uris: set[str]) -> int:
        if not canonical_uris:
            return 0
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT source_id FROM knowledge_sources
                WHERE collection_id = ? AND canonical_uri IN ({})
                """.format(",".join("?" for _ in canonical_uris)),
                (collection_id, *sorted(canonical_uris)),
            ).fetchall()
            source_ids = [row["source_id"] for row in rows]
            if not source_ids:
                return 0
            chunk_rows = connection.execute(
                """
                SELECT chunk_id FROM knowledge_chunks
                WHERE source_id IN ({})
                """.format(",".join("?" for _ in source_ids)),
                source_ids,
            ).fetchall()
            _delete_fts(connection, [row["chunk_id"] for row in chunk_rows])
            connection.execute(
                "DELETE FROM knowledge_sources WHERE source_id IN ({})".format(
                    ",".join("?" for _ in source_ids)
                ),
                source_ids,
            )
        return len(source_ids)

    def replace_document(
        self,
        *,
        collection_id: str,
        source_root: Path,
        document: LoadedDocument,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        embedding_model: str,
        embedding_dimension: int,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunk and embedding counts must match")
        for embedding in embeddings:
            if len(embedding) != embedding_dimension:
                raise ValueError("embedding dimension does not match response dimension")
        now = _now()
        canonical_uri = document.path.as_posix()
        source_id = _stable_id("source", collection_id, canonical_uri)
        document_id = _stable_id("document", source_id, document.content_hash)
        metadata = {"root": source_root.as_posix(), "relative_path": document.relative_path}
        with connect(self.database_path) as connection:
            old_chunks = connection.execute(
                "SELECT chunk_id FROM knowledge_chunks WHERE source_id = ?",
                (source_id,),
            ).fetchall()
            _delete_fts(connection, [row["chunk_id"] for row in old_chunks])
            connection.execute("DELETE FROM knowledge_sources WHERE source_id = ?", (source_id,))
            connection.execute(
                """
                INSERT INTO knowledge_sources (
                  source_id, collection_id, source_type, canonical_uri, display_name,
                  content_hash, indexed_at, metadata_json, missing
                )
                VALUES (?, ?, 'filesystem', ?, ?, ?, ?, ?, 0)
                """,
                (
                    source_id,
                    collection_id,
                    canonical_uri,
                    document.relative_path,
                    document.content_hash,
                    now,
                    json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                ),
            )
            connection.execute(
                """
                INSERT INTO knowledge_documents (
                  document_id, source_id, collection_id, media_type, language, content_hash,
                  size_bytes, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    source_id,
                    collection_id,
                    document.media_type,
                    document.language,
                    document.content_hash,
                    document.size_bytes,
                    now,
                ),
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                chunk_id = _stable_id("chunk", document_id, str(chunk.ordinal), chunk.text_hash)
                embedding_json = json.dumps(
                    [round(float(value), 8) for value in embedding],
                    separators=(",", ":"),
                )
                connection.execute(
                    """
                    INSERT INTO knowledge_chunks (
                      chunk_id, document_id, collection_id, source_id, ordinal, text, text_hash,
                      start_line, end_line, char_count, embedding_model, embedding_dimension,
                      embedding_json, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        document_id,
                        collection_id,
                        source_id,
                        chunk.ordinal,
                        chunk.text,
                        chunk.text_hash,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.char_count,
                        embedding_model,
                        embedding_dimension,
                        embedding_json,
                        now,
                    ),
                )
                _insert_fts(connection, chunk_id, collection_id, chunk.text)
            connection.execute(
                "UPDATE knowledge_collections SET updated_at = ? WHERE collection_id = ?",
                (now, collection_id),
            )

    def record_operation(
        self,
        *,
        collection_id: str | None,
        operation_type: str,
        duration_ms: int,
        metadata: dict[str, Any],
    ) -> None:
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO knowledge_operations (
                  operation_id, collection_id, operation_type, created_at, duration_ms,
                  metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    _stable_id("operation", str(time.time_ns())),
                    collection_id,
                    operation_type,
                    _now(),
                    duration_ms,
                    json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                ),
            )

    def lexical_search(self, collection_id: str, query: str, limit: int) -> list[SearchResult]:
        terms = _terms(query)
        if not terms:
            return []
        try:
            return self._fts_search(collection_id, terms, limit)
        except sqlite3.Error:
            return self._like_search(collection_id, terms, limit)

    def vector_candidates(self, collection_id: str, limit: int) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT c.chunk_id, c.collection_id, c.source_id, c.document_id, c.text,
                       c.start_line, c.end_line, c.embedding_json, c.embedding_dimension,
                       s.canonical_uri, s.display_name
                FROM knowledge_chunks c
                JOIN knowledge_sources s ON s.source_id = c.source_id
                WHERE c.collection_id = ?
                ORDER BY c.created_at DESC, c.chunk_id ASC
                LIMIT ?
                """,
                (collection_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def vector_search(
        self,
        collection_id: str,
        query_embedding: list[float],
        *,
        limit: int,
        candidate_limit: int,
    ) -> list[SearchResult]:
        results: list[SearchResult] = []
        for row in self.vector_candidates(collection_id, candidate_limit):
            embedding = json.loads(row["embedding_json"])
            score = _cosine(query_embedding, embedding)
            results.append(_result(row, score, "vector"))
        results.sort(key=lambda item: (-item.score, item.path, item.start_line or 0))
        return results[:limit]

    def hybrid_search(
        self,
        collection_id: str,
        query: str,
        query_embedding: list[float],
        *,
        limit: int,
        candidate_limit: int,
    ) -> list[SearchResult]:
        lexical = self.lexical_search(collection_id, query, max(limit * 4, 20))
        vector = self.vector_search(
            collection_id,
            query_embedding,
            limit=max(limit * 4, 20),
            candidate_limit=candidate_limit,
        )
        combined: dict[str, SearchResult] = {}
        scores: dict[str, float] = defaultdict(float)
        lexical_ranks: dict[str, int] = {}
        vector_ranks: dict[str, int] = {}
        for rank, result in enumerate(lexical, start=1):
            combined[result.chunk_id] = result
            lexical_ranks[result.chunk_id] = rank
            scores[result.chunk_id] += _rrf_score(rank)
        for rank, result in enumerate(vector, start=1):
            combined.setdefault(result.chunk_id, result)
            vector_ranks[result.chunk_id] = rank
            scores[result.chunk_id] += _rrf_score(rank)
        merged = [
            SearchResult(
                chunk_id=result.chunk_id,
                collection_id=result.collection_id,
                source_id=result.source_id,
                document_id=result.document_id,
                path=result.path,
                display_name=result.display_name,
                start_line=result.start_line,
                end_line=result.end_line,
                text=result.text,
                score=scores[result.chunk_id],
                method="hybrid",
            )
            for result in combined.values()
        ]
        merged.sort(
            key=lambda item: (
                -item.score,
                lexical_ranks.get(item.chunk_id, 10**9),
                vector_ranks.get(item.chunk_id, 10**9),
                item.path,
                item.start_line or 0,
            )
        )
        return merged[:limit]

    def _fts_search(
        self,
        collection_id: str,
        terms: list[str],
        limit: int,
    ) -> list[SearchResult]:
        query = " OR ".join(f'"{term}"' for term in terms)
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT c.chunk_id, c.collection_id, c.source_id, c.document_id, c.text,
                       c.start_line, c.end_line, s.canonical_uri, s.display_name,
                       bm25(knowledge_chunks_fts) AS rank
                FROM knowledge_chunks_fts
                JOIN knowledge_chunks c ON c.chunk_id = knowledge_chunks_fts.chunk_id
                JOIN knowledge_sources s ON s.source_id = c.source_id
                WHERE knowledge_chunks_fts.collection_id = ?
                  AND knowledge_chunks_fts MATCH ?
                ORDER BY rank ASC, c.chunk_id ASC
                LIMIT ?
                """,
                (collection_id, query, limit),
            ).fetchall()
        return [_result(row, 1.0 / (1.0 + abs(float(row["rank"]))), "lexical") for row in rows]

    def _like_search(
        self,
        collection_id: str,
        terms: list[str],
        limit: int,
    ) -> list[SearchResult]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT c.chunk_id, c.collection_id, c.source_id, c.document_id, c.text,
                       c.start_line, c.end_line, s.canonical_uri, s.display_name
                FROM knowledge_chunks c
                JOIN knowledge_sources s ON s.source_id = c.source_id
                WHERE c.collection_id = ?
                """,
                (collection_id,),
            ).fetchall()
        results = []
        for row in rows:
            text = row["text"].lower()
            hits = sum(text.count(term) for term in terms)
            if hits:
                results.append(_result(row, hits / max(1, len(text)), "lexical"))
        results.sort(key=lambda item: (-item.score, item.path, item.start_line or 0))
        return results[:limit]


def _collection(row: sqlite3.Row) -> Collection:
    return Collection(
        collection_id=row["collection_id"],
        name=row["name"],
        description=row["description"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _result(row: sqlite3.Row | dict[str, Any], score: float, method: str) -> SearchResult:
    return SearchResult(
        chunk_id=row["chunk_id"],
        collection_id=row["collection_id"],
        source_id=row["source_id"],
        document_id=row["document_id"],
        path=row["canonical_uri"],
        display_name=row["display_name"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        text=row["text"],
        score=float(score),
        method=method,
    )


def _insert_fts(
    connection: sqlite3.Connection,
    chunk_id: str,
    collection_id: str,
    text: str,
) -> None:
    try:
        connection.execute(
            "INSERT INTO knowledge_chunks_fts (chunk_id, collection_id, text) VALUES (?, ?, ?)",
            (chunk_id, collection_id, text),
        )
    except sqlite3.Error:
        return


def _delete_fts(connection: sqlite3.Connection, chunk_ids: list[str]) -> None:
    if not chunk_ids:
        return
    try:
        connection.execute(
            "DELETE FROM knowledge_chunks_fts WHERE chunk_id IN ({})".format(
                ",".join("?" for _ in chunk_ids)
            ),
            chunk_ids,
        )
    except sqlite3.Error:
        return


def _terms(query: str) -> list[str]:
    return [
        token
        for token in "".join(char.lower() if char.isalnum() else " " for char in query).split()
        if len(token) > 2
    ]


def _cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _rrf_score(rank: int, *, rank_constant: int = 60) -> float:
    return 1.0 / (rank_constant + rank)


def _normalize(results: list[SearchResult]) -> list[SearchResult]:
    if not results:
        return []
    max_score = max(result.score for result in results) or 1.0
    return [
        SearchResult(
            chunk_id=result.chunk_id,
            collection_id=result.collection_id,
            source_id=result.source_id,
            document_id=result.document_id,
            path=result.path,
            display_name=result.display_name,
            start_line=result.start_line,
            end_line=result.end_line,
            text=result.text,
            score=result.score / max_score,
            method=result.method,
        )
        for result in results
    ]


def _stable_id(*parts: str) -> str:
    import hashlib

    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat()
