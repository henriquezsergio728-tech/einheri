from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from einheri.config import Settings
from einheri.knowledge.chunking import chunk_text
from einheri.knowledge.models import Collection, SearchMode, SearchResult
from einheri.knowledge.sources import SourceSecurityError, discover_documents
from einheri.orchestration.service import OrchestrationError
from einheri.providers.base import (
    EmbeddingProvider,
    ProviderEmbeddingRequest,
    ProviderInferenceError,
    ProviderMalformedResponse,
    ProviderTimeout,
    ProviderUnavailable,
)
from einheri.storage.knowledge import KnowledgeRepository

logger = logging.getLogger(__name__)


class KnowledgeService:
    def __init__(
        self,
        settings: Settings,
        repository: KnowledgeRepository,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.embedding_provider = embedding_provider

    async def embedding_status(self) -> dict[str, Any]:
        try:
            models = await self.embedding_provider.list_models()
        except (ProviderUnavailable, ProviderTimeout, ProviderInferenceError):
            return {
                "enabled": self.settings.knowledge.enabled,
                "embedding_model": self.settings.models.embedding,
                "embedding_available": False,
            }
        available = {model.name for model in models}
        return {
            "enabled": self.settings.knowledge.enabled,
            "embedding_model": self.settings.models.embedding,
            "embedding_available": self.settings.models.embedding in available,
        }

    def create_collection(self, name: str, description: str | None = None) -> Collection:
        self._require_enabled()
        return self.repository.create_collection(name, description)

    def list_collections(self) -> list[Collection]:
        self._require_enabled()
        return self.repository.list_collections()

    def get_collection(self, collection: str) -> Collection:
        self._require_enabled()
        try:
            return self.repository.get_collection(collection)
        except KeyError as exc:
            raise OrchestrationError(
                "COLLECTION_NOT_FOUND",
                "Knowledge collection was not found.",
                {"collection": collection},
            ) from exc

    def delete_collection(self, collection: str) -> None:
        self._require_enabled()
        self.get_collection(collection)
        self.repository.delete_collection(collection)

    def status(self, collection: str) -> dict[str, Any]:
        self._require_enabled()
        item = self.get_collection(collection)
        data = self.repository.status(item.collection_id)
        roots = self.repository.source_roots(item.collection_id)
        if roots:
            data["freshness"] = self.freshness(collection)
        else:
            data["freshness"] = {
                "state": "UNINDEXED",
                "summary": "No indexed filesystem sources are recorded.",
                "roots": [],
                "added": [],
                "modified": [],
                "deleted": [],
                "errors": [],
            }
        return data

    def source_status(self, collection: str, path: Path | str) -> dict[str, Any]:
        self._require_enabled()
        item = self.get_collection(collection)
        return self.repository.source_status(item.collection_id, Path(path))

    def freshness(self, collection: str, path: Path | str | None = None) -> dict[str, Any]:
        self._require_enabled()
        item = self.get_collection(collection)
        indexed = self.repository.source_hashes(item.collection_id)
        roots = (
            [Path(path)]
            if path is not None
            else [Path(root) for root in self.repository.source_roots(item.collection_id)]
        )
        if not roots:
            return {
                "state": "UNINDEXED",
                "summary": "No indexed filesystem sources are recorded.",
                "roots": [],
                "added": [],
                "modified": [],
                "deleted": [],
                "errors": [],
            }
        added: list[str] = []
        modified: list[str] = []
        errors: list[str] = []
        seen: set[str] = set()
        for root in roots:
            try:
                _, documents, counts = discover_documents(
                    root,
                    ignore_patterns=self.settings.knowledge.ignore_patterns,
                    secret_patterns=self.settings.knowledge.secret_patterns,
                )
            except SourceSecurityError as exc:
                errors.append(str(exc))
                continue
            if counts.get("errors", 0):
                errors.append(f"{root}: {counts['errors']} source files could not be read")
            for document in documents:
                uri = document.path.as_posix()
                seen.add(uri)
                stored = indexed.get(uri)
                if stored is None:
                    added.append(uri)
                elif stored["content_hash"] != document.content_hash:
                    modified.append(uri)
        indexed_under_roots = {
            uri
            for uri in indexed
            if any(_is_under(Path(uri), root.expanduser().resolve()) for root in roots)
        }
        deleted = sorted(indexed_under_roots - seen)
        if errors:
            state = "ERROR"
        elif added or modified or deleted:
            state = "STALE"
        elif indexed:
            state = "FRESH"
        else:
            state = "UNINDEXED"
        return {
            "state": state,
            "summary": _freshness_summary(state, added, modified, deleted, errors),
            "roots": [root.expanduser().resolve().as_posix() for root in roots],
            "added": sorted(added),
            "modified": sorted(modified),
            "deleted": deleted,
            "errors": errors,
        }

    async def index_path(
        self,
        collection: str,
        path: Path | str,
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        self._require_enabled()
        item = self.get_collection(collection)
        started = time.perf_counter()
        _emit(progress_callback, {"event": "scan_started", "collection": item.name})
        try:
            root, documents, counts = discover_documents(
                path,
                ignore_patterns=self.settings.knowledge.ignore_patterns,
                secret_patterns=self.settings.knowledge.secret_patterns,
            )
        except SourceSecurityError as exc:
            raise OrchestrationError(
                "SOURCE_SECURITY_ERROR",
                str(exc),
                {"path": str(path)},
            ) from exc
        _emit(
            progress_callback,
            {
                "event": "scan_completed",
                "collection": item.name,
                "files_discovered": counts["files_discovered"],
                "files_skipped": counts["files_skipped"],
                "binary_files_skipped": counts["binary_files_skipped"],
                "secret_files_skipped": counts["secret_files_skipped"],
            },
        )
        await self._require_embedding_model()

        known = self.repository.known_source_uris(item.collection_id)
        seen = {document.path.as_posix() for document in documents}
        deleted = self.repository.mark_sources_missing(item.collection_id, known - seen)
        changed = 0
        unchanged = 0
        indexed = 0
        chunks_created = 0
        embedding_batches = 0
        for index, document in enumerate(documents, start=1):
            if self.repository.source_hash(item.collection_id, document.path.as_posix()) == (
                document.content_hash
            ):
                unchanged += 1
                _emit(
                    progress_callback,
                    {
                        "event": "file_processed",
                        "files_processed": index,
                        "files_discovered": len(documents),
                        "files_unchanged": unchanged,
                        "files_changed": changed,
                        "chunks_created": chunks_created,
                        "embedding_batches": embedding_batches,
                    },
                )
                continue
            chunks = chunk_text(
                document.text,
                target_chars=self.settings.knowledge.target_chunk_chars,
                overlap_chars=self.settings.knowledge.chunk_overlap_chars,
            )
            if not chunks:
                counts["files_skipped"] += 1
                _emit(
                    progress_callback,
                    {
                        "event": "file_processed",
                        "files_processed": index,
                        "files_discovered": len(documents),
                        "files_unchanged": unchanged,
                        "files_changed": changed,
                        "files_skipped": counts["files_skipped"],
                        "chunks_created": chunks_created,
                        "embedding_batches": embedding_batches,
                    },
                )
                continue
            embeddings: list[list[float]] = []
            for batch in _batches(chunks, self.settings.knowledge.batch_size):
                response = await self._embed([chunk.text for chunk in batch])
                embeddings.extend(response["embeddings"])
                embedding_dimension = response["dimension"]
                embedding_batches += 1
            self.repository.replace_document(
                collection_id=item.collection_id,
                source_root=root,
                document=document,
                chunks=chunks,
                embeddings=embeddings,
                embedding_model=self.settings.models.embedding,
                embedding_dimension=embedding_dimension,
            )
            changed += 1
            indexed += 1
            chunks_created += len(chunks)
            _emit(
                progress_callback,
                {
                    "event": "file_processed",
                    "files_processed": index,
                    "files_discovered": len(documents),
                    "files_unchanged": unchanged,
                    "files_changed": changed,
                    "documents_indexed": indexed,
                    "chunks_created": chunks_created,
                    "embedding_batches": embedding_batches,
                },
            )
        duration_ms = int((time.perf_counter() - started) * 1000)
        result = {
            **counts,
            "files_processed": len(documents),
            "files_changed": changed,
            "files_unchanged": unchanged,
            "documents_indexed": indexed,
            "chunks_created": chunks_created,
            "embedding_batches": embedding_batches,
            "documents_deleted": deleted,
            "duration_ms": duration_ms,
            "collection_id": item.collection_id,
            "collection": item.name,
        }
        self.repository.record_operation(
            collection_id=item.collection_id,
            operation_type="index",
            duration_ms=duration_ms,
            metadata={key: value for key, value in result.items() if key not in {"collection"}},
        )
        logger.info(
            "knowledge_index_complete",
            extra={
                "collection_id": item.collection_id,
                "documents_indexed": indexed,
                "chunks_created": chunks_created,
                "embedding_batches": embedding_batches,
                "duration_ms": duration_ms,
            },
        )
        _emit(progress_callback, {"event": "index_completed", **result})
        return result

    async def search(
        self,
        collection: str,
        query: str,
        *,
        top_k: int,
        mode: SearchMode,
    ) -> list[SearchResult]:
        self._require_enabled()
        item = self.get_collection(collection)
        started = time.perf_counter()
        if mode == "lexical":
            results = self.repository.lexical_search(item.collection_id, query, top_k)
        else:
            await self._require_embedding_model()
            embedding = (await self._embed([query]))["embeddings"][0]
            if mode == "vector":
                self._validate_query_embedding_dimension(item.collection_id, embedding)
                results = self.repository.vector_search(
                    item.collection_id,
                    embedding,
                    limit=top_k,
                    candidate_limit=self.settings.knowledge.max_vector_candidates,
                )
            else:
                self._validate_query_embedding_dimension(item.collection_id, embedding)
                results = self.repository.hybrid_search(
                    item.collection_id,
                    query,
                    embedding,
                    limit=top_k,
                    candidate_limit=self.settings.knowledge.max_vector_candidates,
                )
        duration_ms = int((time.perf_counter() - started) * 1000)
        self.repository.record_operation(
            collection_id=item.collection_id,
            operation_type="search",
            duration_ms=duration_ms,
            metadata={"mode": mode, "result_count": len(results), "top_k": top_k},
        )
        logger.info(
            "knowledge_search_complete",
            extra={
                "collection_id": item.collection_id,
                "retrieval_mode": mode,
                "result_count": len(results),
                "duration_ms": duration_ms,
            },
        )
        return results

    def _validate_query_embedding_dimension(
        self,
        collection_id: str,
        query_embedding: list[float],
    ) -> None:
        dimension = self.repository.embedding_dimension(collection_id)
        if dimension is not None and len(query_embedding) != dimension:
            raise OrchestrationError(
                "EMBEDDING_FAILED",
                "Query embedding dimension does not match indexed collection embeddings.",
                {
                    "expected_dimension": dimension,
                    "actual_dimension": len(query_embedding),
                    "model": self.settings.models.embedding,
                },
            )

    async def _require_embedding_model(self) -> None:
        status = await self.embedding_status()
        if not status["embedding_available"]:
            raise OrchestrationError(
                "EMBEDDING_MODEL_UNAVAILABLE",
                "The configured local embedding model is not installed in Ollama.",
                {"model": self.settings.models.embedding},
            )

    async def _embed(self, texts: list[str]) -> dict[str, Any]:
        try:
            response = await self.embedding_provider.embed(
                ProviderEmbeddingRequest(
                    model=self.settings.models.embedding,
                    texts=texts,
                    keep_alive=self.settings.ollama.embedding_keep_alive,
                )
            )
        except ProviderUnavailable as exc:
            raise OrchestrationError("OLLAMA_UNAVAILABLE", str(exc)) from exc
        except ProviderTimeout as exc:
            raise OrchestrationError("INFERENCE_TIMEOUT", str(exc)) from exc
        except (ProviderInferenceError, ProviderMalformedResponse) as exc:
            raise OrchestrationError("EMBEDDING_FAILED", str(exc)) from exc
        return {"embeddings": response.embeddings, "dimension": response.dimension}

    def _require_enabled(self) -> None:
        if not self.settings.knowledge.enabled:
            raise OrchestrationError(
                "KNOWLEDGE_DISABLED",
                "Knowledge features are disabled by configuration.",
            )


def _batches(items: list[Any], size: int) -> list[list[Any]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _emit(callback: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    if callback is not None:
        callback(event)


def _is_under(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _freshness_summary(
    state: str,
    added: list[str],
    modified: list[str],
    deleted: list[str],
    errors: list[str],
) -> str:
    if state == "FRESH":
        return "Knowledge sources match the indexed hashes."
    if state == "UNINDEXED":
        return "No indexed filesystem sources are recorded."
    if state == "ERROR":
        return f"Freshness check failed for {len(errors)} source root(s)."
    return (
        f"Knowledge is stale: added={len(added)} modified={len(modified)} deleted={len(deleted)}."
    )
