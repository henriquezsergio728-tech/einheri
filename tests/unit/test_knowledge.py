from __future__ import annotations

import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest

from einheri.config import Settings
from einheri.knowledge.chunking import chunk_text, sha256_text
from einheri.knowledge.models import SearchResult
from einheri.knowledge.service import KnowledgeService
from einheri.knowledge.sources import (
    SUPPORTED_NAMES,
    SUPPORTED_SUFFIXES,
    SourceSecurityError,
    discover_documents,
)
from einheri.orchestration.service import OrchestrationError
from einheri.storage.database import connect, initialize
from einheri.storage.knowledge import KnowledgeRepository
from einheri.storage.repository import BudgetRepository, TelemetryRepository
from tests.fixtures.fakes import FakeProvider


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        storage={"database_path": tmp_path / "ai.db"},
        knowledge={"target_chunk_chars": 220, "chunk_overlap_chars": 20, "batch_size": 2},
    )


def test_source_path_security_and_filters(tmp_path):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "keep.md").write_text("Einheri local Ollama inference.\n", encoding="utf-8")
    (root / ".env").write_text("API_KEY=synthetic-secret-value\n", encoding="utf-8")
    (root / "blob.txt").write_bytes(b"hello\x00world")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "skip.md").write_text("ignored\n", encoding="utf-8")
    outside = tmp_path / "outside.md"
    outside.write_text("escaped\n", encoding="utf-8")
    (root / "escaped.md").symlink_to(outside)

    _, documents, counts = discover_documents(
        root,
        ignore_patterns=Settings().knowledge.ignore_patterns,
        secret_patterns=Settings().knowledge.secret_patterns,
    )

    assert [document.relative_path for document in documents] == ["keep.md"]
    assert counts["secret_files_skipped"] == 1
    assert counts["binary_files_skipped"] == 1
    assert counts["files_skipped"] >= 2
    with pytest.raises(SourceSecurityError):
        discover_documents("/", ignore_patterns=[], secret_patterns=[])
    with pytest.raises(SourceSecurityError):
        discover_documents("~", ignore_patterns=[], secret_patterns=[])
    with pytest.raises(SourceSecurityError):
        discover_documents("/home", ignore_patterns=[], secret_patterns=[])
    with pytest.raises(SourceSecurityError):
        discover_documents("/etc", ignore_patterns=[], secret_patterns=[])
    with pytest.raises(SourceSecurityError):
        discover_documents(root / ".." / "outside.md", ignore_patterns=[], secret_patterns=[])


def test_supported_file_types_cover_phase3a_requirements():
    assert {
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
    } <= SUPPORTED_SUFFIXES
    assert {"dockerfile", "makefile"} <= SUPPORTED_NAMES


def test_deterministic_chunking_overlap_and_lines():
    text = "\n".join(f"line {index} has useful content" for index in range(1, 12))
    chunks = chunk_text(text, target_chars=90, overlap_chars=15)
    assert chunks == chunk_text(text, target_chars=90, overlap_chars=15)
    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    assert chunks[0].end_line is not None
    assert chunks[1].start_line is not None
    assert chunks[0].text_hash == sha256_text(chunks[0].text)


@pytest.mark.asyncio
async def test_indexing_idempotent_changed_and_deleted_sources(tmp_path):
    settings = _settings(tmp_path)
    provider = FakeProvider()
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    service.create_collection("phase3")
    docs = tmp_path / "docs"
    docs.mkdir()
    alpha = docs / "alpha.md"
    beta = docs / "beta.md"
    alpha.write_text("Einheri uses Ollama for local inference.\n", encoding="utf-8")
    beta.write_text("Cloud budget spending uses conservative ceilings.\n", encoding="utf-8")

    first = await service.index_path("phase3", docs)
    second = await service.index_path("phase3", docs)
    requests_after_second = len(provider.embedding_requests)
    alpha.write_text("Einheri uses direct Ollama access for local inference.\n", encoding="utf-8")
    beta.unlink()
    third = await service.index_path("phase3", docs)

    assert first["documents_indexed"] == 2
    assert second["documents_indexed"] == 0
    assert second["files_unchanged"] == 2
    assert len(provider.embedding_requests) == requests_after_second + 1
    assert third["documents_indexed"] == 1
    assert third["documents_deleted"] == 1
    status = service.status("phase3")
    assert status["documents"] == 1
    with sqlite3.connect(settings.storage.database_path) as connection:
        chunks = connection.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0]
    assert chunks == status["chunks"]

    stale_lexical = await service.search("phase3", "budget spending", top_k=5, mode="lexical")
    stale_vector = await service.search("phase3", "budget spending", top_k=5, mode="vector")
    fresh_hybrid = await service.search("phase3", "direct Ollama access", top_k=5, mode="hybrid")
    assert "beta.md" not in {result.display_name for result in stale_lexical}
    assert "beta.md" not in {result.display_name for result in stale_vector}
    assert fresh_hybrid[0].display_name == "alpha.md"


@pytest.mark.asyncio
async def test_freshness_detects_add_modify_delete_without_embeddings(tmp_path):
    settings = _settings(tmp_path)
    provider = FakeProvider()
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    service.create_collection("fresh")
    docs = tmp_path / "fresh"
    docs.mkdir()
    note = docs / "note.md"
    note.write_text("SKALD-681 is indexed.\n", encoding="utf-8")
    await service.index_path("fresh", docs)
    provider.embedding_requests.clear()

    assert service.freshness("fresh", docs)["state"] == "FRESH"
    assert provider.embedding_requests == []

    note.write_text("SKALD-682 is modified.\n", encoding="utf-8")
    modified = service.freshness("fresh", docs)
    assert modified["state"] == "STALE"
    assert modified["modified"] == [note.as_posix()]
    assert provider.embedding_requests == []

    extra = docs / "extra.md"
    extra.write_text("new file\n", encoding="utf-8")
    added = service.freshness("fresh", docs)
    assert added["state"] == "STALE"
    assert extra.as_posix() in added["added"]
    assert provider.embedding_requests == []

    note.unlink()
    deleted = service.freshness("fresh", docs)
    assert deleted["state"] == "STALE"
    assert note.as_posix() in deleted["deleted"]
    assert provider.embedding_requests == []


@pytest.mark.asyncio
async def test_refresh_updates_stale_sources_and_failed_refresh_stays_stale(tmp_path):
    settings = _settings(tmp_path)
    provider = FakeProvider()
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    service.create_collection("refresh")
    docs = tmp_path / "refresh"
    docs.mkdir()
    note = docs / "note.md"
    note.write_text("SKALD-681 before refresh.\n", encoding="utf-8")
    await service.index_path("refresh", docs)

    note.write_text("SKALD-682 after refresh.\n", encoding="utf-8")
    assert service.freshness("refresh", docs)["state"] == "STALE"
    await service.index_path("refresh", docs)
    assert service.freshness("refresh", docs)["state"] == "FRESH"
    results = await service.search("refresh", "SKALD-682", top_k=3, mode="lexical")
    assert results and "SKALD-682" in results[0].text

    failing = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        FakeProvider(reachable=False),
    )
    note.write_text("SKALD-683 failed refresh.\n", encoding="utf-8")
    with pytest.raises(OrchestrationError):
        await failing.index_path("refresh", docs)
    assert failing.freshness("refresh", docs)["state"] == "STALE"


@pytest.mark.asyncio
async def test_fts_synchronizes_create_update_delete_and_collection_delete(tmp_path):
    settings = _settings(tmp_path)
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        FakeProvider(),
    )
    service.create_collection("fts")
    docs = tmp_path / "fts"
    docs.mkdir()
    note = docs / "note.md"
    note.write_text("oldlexicaltokenalpha is present.\n", encoding="utf-8")
    await service.index_path("fts", docs)
    assert await service.search("fts", "oldlexicaltokenalpha", top_k=3, mode="lexical")

    note.write_text("newlexicaltokenbeta is present.\n", encoding="utf-8")
    await service.index_path("fts", docs)
    assert not await service.search("fts", "oldlexicaltokenalpha", top_k=3, mode="lexical")
    assert await service.search("fts", "newlexicaltokenbeta", top_k=3, mode="lexical")

    service.delete_collection("fts")
    with sqlite3.connect(settings.storage.database_path) as connection:
        counts = {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in (
                "knowledge_sources",
                "knowledge_documents",
                "knowledge_chunks",
                "knowledge_chunks_fts",
            )
        }
    assert counts == {
        "knowledge_sources": 0,
        "knowledge_documents": 0,
        "knowledge_chunks": 0,
        "knowledge_chunks_fts": 0,
    }


@pytest.mark.asyncio
async def test_retrieval_modes_and_collection_isolation(tmp_path):
    settings = _settings(tmp_path)
    provider = FakeProvider()
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    service.create_collection("one")
    service.create_collection("two")
    one = tmp_path / "one"
    two = tmp_path / "two"
    one.mkdir()
    two.mkdir()
    (one / "budget.md").write_text(
        "Cloud budget admission uses configured conservative cost ceilings.\n",
        encoding="utf-8",
    )
    (two / "privacy.md").write_text(
        "Secret material must not be forwarded to cloud providers.\n",
        encoding="utf-8",
    )
    await service.index_path("one", one)
    await service.index_path("two", two)

    lexical = await service.search("one", "cloud spending budget", top_k=3, mode="lexical")
    vector = await service.search("one", "cloud spending budget", top_k=3, mode="vector")
    hybrid = await service.search("one", "cloud spending budget", top_k=3, mode="hybrid")

    assert lexical[0].display_name == "budget.md"
    assert vector[0].display_name == "budget.md"
    assert hybrid[0].display_name == "budget.md"
    collection_id = service.get_collection("one").collection_id
    assert all(result.collection_id == collection_id for result in hybrid)
    assert "privacy.md" not in {result.display_name for result in hybrid}


def test_hybrid_search_keeps_exact_lexical_evidence_above_vector_only_noise(tmp_path, monkeypatch):
    repo = KnowledgeRepository(tmp_path / "ai.db")
    lexical = SearchResult(
        chunk_id="lexical-exact",
        collection_id="collection",
        source_id="source-lexical",
        document_id="doc-lexical",
        path="/repo/workspace.py",
        display_name="workspace.py",
        start_line=1,
        end_line=2,
        text="mark_stale_running_interrupted handles interrupted index runs",
        score=1.0,
        method="lexical",
    )
    vector_only = SearchResult(
        chunk_id="vector-noise",
        collection_id="collection",
        source_id="source-vector",
        document_id="doc-vector",
        path="/repo/noise.md",
        display_name="noise.md",
        start_line=1,
        end_line=2,
        text="nearby but not exact",
        score=1.0,
        method="vector",
    )

    monkeypatch.setattr(repo, "lexical_search", lambda *_args: [lexical])
    monkeypatch.setattr(repo, "vector_search", lambda *_args, **_kwargs: [vector_only])

    results = repo.hybrid_search(
        "collection",
        "interrupted knowledge indexing",
        [0.1],
        limit=2,
        candidate_limit=2,
    )

    assert [result.display_name for result in results] == ["workspace.py", "noise.md"]


def test_hybrid_search_rewards_cross_channel_agreement(tmp_path, monkeypatch):
    repo = KnowledgeRepository(tmp_path / "ai.db")
    agreed_lexical = SearchResult(
        chunk_id="agreed",
        collection_id="collection",
        source_id="source-agreed",
        document_id="doc-agreed",
        path="/repo/agreed.md",
        display_name="agreed.md",
        start_line=1,
        end_line=2,
        text="same relevant chunk",
        score=0.2,
        method="lexical",
    )
    agreed_vector = SearchResult(
        chunk_id="agreed",
        collection_id="collection",
        source_id="source-agreed",
        document_id="doc-agreed",
        path="/repo/agreed.md",
        display_name="agreed.md",
        start_line=1,
        end_line=2,
        text="same relevant chunk",
        score=0.2,
        method="vector",
    )
    vector_only = SearchResult(
        chunk_id="vector-only",
        collection_id="collection",
        source_id="source-vector",
        document_id="doc-vector",
        path="/repo/vector.md",
        display_name="vector.md",
        start_line=1,
        end_line=2,
        text="high vector neighbor",
        score=1.0,
        method="vector",
    )

    monkeypatch.setattr(repo, "lexical_search", lambda *_args: [agreed_lexical])
    monkeypatch.setattr(
        repo,
        "vector_search",
        lambda *_args, **_kwargs: [vector_only, agreed_vector],
    )

    results = repo.hybrid_search(
        "collection",
        "agreement",
        [0.1],
        limit=2,
        candidate_limit=2,
    )

    assert [result.chunk_id for result in results] == ["agreed", "vector-only"]
    assert results[0].method == "hybrid"


def test_hybrid_search_keeps_stable_ties(tmp_path, monkeypatch):
    repo = KnowledgeRepository(tmp_path / "ai.db")
    alpha = SearchResult(
        chunk_id="alpha",
        collection_id="collection",
        source_id="source-alpha",
        document_id="doc-alpha",
        path="/repo/a.md",
        display_name="a.md",
        start_line=10,
        end_line=11,
        text="alpha",
        score=1.0,
        method="lexical",
    )
    beta = SearchResult(
        chunk_id="beta",
        collection_id="collection",
        source_id="source-beta",
        document_id="doc-beta",
        path="/repo/b.md",
        display_name="b.md",
        start_line=1,
        end_line=2,
        text="beta",
        score=1.0,
        method="lexical",
    )

    monkeypatch.setattr(repo, "lexical_search", lambda *_args: [alpha, beta])
    monkeypatch.setattr(repo, "vector_search", lambda *_args, **_kwargs: [])

    first = repo.hybrid_search("collection", "query", [0.1], limit=2, candidate_limit=2)
    second = repo.hybrid_search("collection", "query", [0.1], limit=2, candidate_limit=2)

    assert [result.chunk_id for result in first] == ["alpha", "beta"]
    assert [result.chunk_id for result in second] == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_collection_isolation_with_same_phrase_all_modes(tmp_path):
    settings = _settings(tmp_path)
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        FakeProvider(),
    )
    service.create_collection("a")
    service.create_collection("b")
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "answer.md").write_text(
        "shared query phrase answer-alpha local Ollama.\n",
        encoding="utf-8",
    )
    (b / "answer.md").write_text(
        "shared query phrase answer-beta cloud budget.\n",
        encoding="utf-8",
    )
    await service.index_path("a", a)
    await service.index_path("b", b)

    for collection, expected, forbidden in (
        ("a", "answer-alpha", "answer-beta"),
        ("b", "answer-beta", "answer-alpha"),
    ):
        for mode in ("lexical", "vector", "hybrid"):
            results = await service.search(collection, "shared query phrase", top_k=5, mode=mode)
            text = "\n".join(result.text for result in results)
            assert expected in text
            assert forbidden not in text


@pytest.mark.asyncio
async def test_secret_generated_and_binary_runtime_exclusion(tmp_path, caplog):
    settings = _settings(tmp_path)
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        FakeProvider(),
    )
    service.create_collection("secrets")
    root = tmp_path / "secrets"
    root.mkdir()
    (root / "normal.md").write_text("normalpublicsearchable.\n", encoding="utf-8")
    secret_files = {
        ".env": "secretenvalpha",
        ".env.local": "secretenvlocalbeta",
        "private.pem": "secretpemgamma",
        "server.key": "secretkeydelta",
        "credentials.json": "secretcredentialsepsilon",
        "my-secret.txt": "secretfilezeta",
    }
    for name, sentinel in secret_files.items():
        (root / name).write_text(f"{sentinel}\n", encoding="utf-8")
    for directory in (".git", "node_modules", "target", "dist", "build", "__pycache__"):
        (root / directory).mkdir()
        (root / directory / "ignored.md").write_text(f"sentinel-{directory}\n", encoding="utf-8")
    (root / "binary.txt").write_bytes(b"sentinel-binary\x00")

    result = await service.index_path("secrets", root)

    assert result["documents_indexed"] == 1
    assert result["secret_files_skipped"] == len(secret_files)
    assert result["binary_files_skipped"] == 1
    assert (await service.search("secrets", "normalpublicsearchable", top_k=5, mode="hybrid"))[
        0
    ].display_name == "normal.md"
    for sentinel in secret_files.values():
        assert not await service.search("secrets", sentinel, top_k=5, mode="lexical")
    with sqlite3.connect(settings.storage.database_path) as connection:
        operations = "\n".join(
            row[0] for row in connection.execute("SELECT metadata_json FROM knowledge_operations")
        )
    for sentinel in [*secret_files.values(), "sentinel-binary"]:
        assert sentinel not in operations
        assert sentinel not in caplog.text


@pytest.mark.asyncio
async def test_embedding_dimension_mismatch_fails_clearly(tmp_path):
    class MismatchedQueryProvider(FakeProvider):
        async def embed(self, request):
            response = await super().embed(request)
            if request.texts == ["query"]:
                return response.model_copy(update={"embeddings": [[1.0, 2.0]], "dimension": 2})
            return response

    settings = _settings(tmp_path)
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        MismatchedQueryProvider(),
    )
    service.create_collection("dims")
    docs = tmp_path / "dims"
    docs.mkdir()
    (docs / "note.md").write_text("local Ollama dimension check.\n", encoding="utf-8")
    await service.index_path("dims", docs)

    with pytest.raises(OrchestrationError) as exc_info:
        await service.search("dims", "query", top_k=3, mode="vector")
    assert exc_info.value.code == "EMBEDDING_FAILED"


@pytest.mark.asyncio
async def test_knowledge_never_invokes_cloud_provider_or_stores_secret_text(tmp_path):
    from einheri.main import create_test_app
    from tests.fixtures.fakes import FakeCloudProvider

    settings = _settings(tmp_path)
    cloud = FakeCloudProvider()
    app = create_test_app(settings, FakeProvider(), cloud)
    service = app.state.knowledge_service
    service.create_collection("safe")
    docs = tmp_path / "safe"
    docs.mkdir()
    (docs / "notes.md").write_text("Secret material is redacted before cloud.\n", encoding="utf-8")
    (docs / ".env").write_text("API_KEY=synthetic-secret-value\n", encoding="utf-8")

    await service.index_path("safe", docs)

    assert cloud.requests == []
    with sqlite3.connect(settings.storage.database_path) as connection:
        dump = "\n".join(connection.iterdump())
    assert "synthetic-secret-value" not in dump


def test_phase2_database_migrates_knowledge_tables(tmp_path):
    database = tmp_path / "phase2.db"
    with connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE inference_requests (
              request_id text PRIMARY KEY,
              created_at text NOT NULL,
              profile text NOT NULL,
              task_type text,
              selected_alias text NOT NULL,
              provider text NOT NULL,
              model text NOT NULL,
              complexity_score integer NOT NULL,
              route_reason text NOT NULL,
              forced_model text,
              status text NOT NULL,
              prompt_chars integer NOT NULL,
              message_count integer NOT NULL,
              prompt_tokens integer,
              completion_tokens integer,
              total_tokens integer,
              provider_latency_ms integer,
              total_latency_ms integer,
              error_code text,
              error_message text,
              metadata_json text,
              prompt_content text,
              response_content text
            )
            """
        )
        connection.execute(
            """
            INSERT INTO inference_requests (
              request_id, created_at, profile, selected_alias, provider, model,
              complexity_score, route_reason, status, prompt_chars, message_count
            )
            VALUES ('phase2-request', '2026-08-08T00:00:00+00:00', 'hybrid',
                    'local-fast', 'ollama', 'qwen3:4b-instruct', 1, 'test',
                    'success', 4, 1)
            """
        )
        connection.execute(
            """
            CREATE TABLE ai_attempts (
              attempt_id text PRIMARY KEY,
              request_id text NOT NULL,
              sequence integer NOT NULL,
              created_at text NOT NULL,
              execution_mode text NOT NULL,
              route_trigger text,
              provider text NOT NULL,
              model_alias text NOT NULL,
              provider_model text,
              is_cloud integer NOT NULL,
              status text NOT NULL,
              prompt_tokens integer,
              completion_tokens integer,
              total_tokens integer,
              estimated_cost_usd real,
              actual_cost_usd real,
              reserved_cost_usd real,
              provider_request_id text,
              latency_ms integer,
              error_code text
            )
            """
        )
        connection.execute(
            """
            INSERT INTO ai_attempts (
              attempt_id, request_id, sequence, created_at, execution_mode,
              provider, model_alias, is_cloud, status
            )
            VALUES ('attempt-1', 'phase2-request', 1, '2026-08-08T00:00:00+00:00',
                    'local_only', 'ollama', 'local-fast', 0, 'success')
            """
        )
    initialize(database)
    with sqlite3.connect(database) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual table')"
            ).fetchall()
        }
        attempt_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(ai_attempts)").fetchall()
        }
        request_count = connection.execute("SELECT COUNT(*) FROM inference_requests").fetchone()[0]
        attempt_count = connection.execute("SELECT COUNT(*) FROM ai_attempts").fetchone()[0]
    assert "knowledge_collections" in tables
    assert "knowledge_chunks" in tables
    assert "knowledge_operations" in tables
    assert "knowledge_chunks_fts" in tables
    assert {"provider_reported_cost_usd", "budget_mode", "reservation_basis"} <= attempt_columns
    assert request_count == 1
    assert attempt_count == 1
    assert TelemetryRepository(database).recent(1)[0]["request_id"] == "phase2-request"
    summary = BudgetRepository(database).summary(Decimal("1"), Decimal("1"))
    assert summary["daily_limit_usd"] == 1.0
