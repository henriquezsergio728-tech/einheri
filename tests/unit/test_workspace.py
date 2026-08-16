from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from einheri.api.schemas import (
    ChatResponse,
    CloudInfo,
    RoutingInfo,
    Timing,
    Usage,
)
from einheri.cli import main as cli_main
from einheri.config import Settings
from einheri.knowledge.service import KnowledgeService
from einheri.orchestration.service import OrchestrationError
from einheri.storage.knowledge import KnowledgeRepository
from einheri.storage.workspace import WorkspaceRepository
from tests.fixtures.fakes import FakeProvider


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        storage={"database_path": tmp_path / "ai.db"},
        knowledge={"target_chunk_chars": 220, "chunk_overlap_chars": 20},
    )


def _collection(settings: Settings, name: str):
    return KnowledgeRepository(settings.storage.database_path).create_collection(name)


def test_workspace_storage_resolution_and_run_state(tmp_path):
    settings = _settings(tmp_path)
    repo = WorkspaceRepository(settings.storage.database_path)
    parent = tmp_path / "Projects"
    child = parent / "fin-core"
    sibling = parent / "fin-core-tools"
    child_src = child / "src"
    for path in (child_src, sibling):
        path.mkdir(parents=True)
    parent_collection = _collection(settings, "projects")
    child_collection = _collection(settings, "fin-core")
    parent_ws = repo.create_workspace(
        name="projects",
        canonical_root=parent,
        collection_id=parent_collection.collection_id,
    )
    child_ws = repo.create_workspace(
        name="fin-core",
        canonical_root=child,
        collection_id=child_collection.collection_id,
    )

    assert repo.resolve(parent).workspace_id == parent_ws.workspace_id
    assert repo.resolve(child_src).workspace_id == child_ws.workspace_id
    assert repo.resolve(sibling).workspace_id == parent_ws.workspace_id
    assert repo.resolve(tmp_path / "Projects2") is None

    run = repo.start_run(child_ws.workspace_id)
    repo.finish_run(
        run.run_id,
        status="completed",
        result={
            "files_discovered": 2,
            "files_processed": 2,
            "files_unchanged": 1,
            "documents_indexed": 1,
            "chunks_created": 1,
            "embedding_batches": 1,
        },
    )
    status = repo.status(child_ws.workspace_id)
    assert status["last_run"]["status"] == "completed"
    assert status["last_completed_index_run_id"] == run.run_id

    stale = repo.start_run(child_ws.workspace_id)
    assert repo.get_run(stale.run_id).status == "running"
    repo.mark_stale_running_interrupted(child_ws.workspace_id)
    assert repo.get_run(stale.run_id).status == "interrupted"
    assert repo.status(child_ws.workspace_id)["last_completed_index_run_id"] == run.run_id


def test_invocation_cwd_prefers_wrapper_env(monkeypatch, tmp_path):
    external = tmp_path / "external"
    internal = tmp_path / "Einheri" / "runtime"
    external.mkdir()
    internal.mkdir(parents=True)
    monkeypatch.chdir(internal)
    monkeypatch.setenv("EINHERI_INVOKE_CWD", str(external))

    assert cli_main._invocation_cwd() == external.resolve()


def test_direct_invocation_uses_actual_cwd(monkeypatch, tmp_path):
    cwd = tmp_path / "repo"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.delenv("EINHERI_INVOKE_CWD", raising=False)

    assert cli_main._invocation_cwd() == cwd.resolve()


def test_workspace_outside_einheri_repo_and_non_git_resolution(tmp_path):
    settings = _settings(tmp_path)
    repo = WorkspaceRepository(settings.storage.database_path)
    root = tmp_path / "standalone-workspace"
    child = root / "src"
    child.mkdir(parents=True)
    collection = _collection(settings, "standalone")

    workspace = repo.create_workspace(
        name="standalone",
        canonical_root=root,
        collection_id=collection.collection_id,
    )

    assert repo.resolve(root).workspace_id == workspace.workspace_id
    assert repo.resolve(child).workspace_id == workspace.workspace_id
    assert repo.resolve(tmp_path / "unregistered") is None
    assert not (root / ".git").exists()


def test_workspace_root_uses_git_when_available_and_plain_path_otherwise(tmp_path):
    git_root = tmp_path / "git-project"
    nested = git_root / "src"
    plain = tmp_path / "plain-project"
    nested.mkdir(parents=True)
    plain.mkdir()
    subprocess.run(["git", "init"], cwd=git_root, check=True, capture_output=True)

    assert cli_main._workspace_root(str(nested)) == git_root.resolve()
    assert cli_main._workspace_root(str(plain)) == plain.resolve()


def test_progress_events_are_metadata_only(tmp_path):
    settings = _settings(tmp_path)
    provider = FakeProvider()
    service = KnowledgeService(
        settings,
        KnowledgeRepository(settings.storage.database_path),
        provider,
    )
    service.create_collection("progress")
    docs = tmp_path / "docs"
    docs.mkdir()
    secret = "API_KEY=secret-progress-value"
    (docs / "note.md").write_text(f"safe text {secret}\n", encoding="utf-8")
    events = []

    import asyncio

    asyncio.run(
        service.index_path(
            "progress",
            docs,
            progress_callback=events.append,
        )
    )

    assert [event["event"] for event in events] == [
        "scan_started",
        "scan_completed",
        "file_processed",
        "index_completed",
    ]
    serialized = str(events)
    assert "safe text" not in serialized
    assert "secret-progress-value" not in serialized
    assert "embedding" not in serialized.lower() or "embedding_batches" in serialized


class CapturingService:
    def __init__(self) -> None:
        self.requests = []

    async def chat(self, request, request_id: str):
        self.requests.append(request)
        return ChatResponse(
            request_id=request_id,
            model_alias="local-fast",
            model="qwen3:4b-instruct",
            provider="ollama",
            content="ok",
            usage=Usage(total_tokens=1),
            timing=Timing(total_ms=1, provider_ms=1),
            routing=RoutingInfo(complexity_score=1, reason="test", forced=False),
            cloud=CloudInfo(),
        )


def test_cli_ask_workspace_precedence(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    repo = WorkspaceRepository(settings.storage.database_path)
    root = tmp_path / "repo"
    root.mkdir()
    collection = _collection(settings, "repo")
    repo.create_workspace(
        name="repo",
        canonical_root=root,
        collection_id=collection.collection_id,
    )
    service = CapturingService()

    class Provider:
        async def close(self):
            return None

    async def fake_service(_settings):
        return service, Provider()

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setattr(cli_main, "_service", fake_service)
    monkeypatch.setenv("EINHERI_INVOKE_CWD", str(root))

    runner = CliRunner()
    auto = runner.invoke(cli_main.app, ["ask", "question"])
    explicit = runner.invoke(cli_main.app, ["ask", "question", "--knowledge", "other"])
    opt_out = runner.invoke(cli_main.app, ["ask", "question", "--no-knowledge"])
    phrase = runner.invoke(cli_main.app, ["ask", "please use a tool"])
    conflict = runner.invoke(
        cli_main.app,
        ["ask", "question", "--no-knowledge", "--knowledge", "other"],
    )

    assert auto.exit_code == 0
    assert service.requests[0].knowledge.collections == [collection.collection_id]
    assert service.requests[0].knowledge.top_k == 3
    assert service.requests[0].knowledge.context_max_chars == 4000
    assert service.requests[0].knowledge.max_chunks_per_source == 1
    assert service.requests[0].max_tokens == 384
    assert explicit.exit_code == 0
    assert service.requests[1].knowledge.collections == ["other"]
    assert opt_out.exit_code == 0
    assert service.requests[2].knowledge is None
    assert service.requests[2].metadata["client_surface"] == "cli_interactive"
    assert service.requests[2].metadata["workspace_id"]
    assert service.requests[2].metadata["caller_cwd"] == root.as_posix()
    assert service.requests[2].max_tokens == 256
    assert phrase.exit_code == 0
    assert service.requests[3].tools_enabled is False
    assert conflict.exit_code == 2
    assert "--no-knowledge cannot be combined" in conflict.output


def test_cli_ask_explicit_grounded_overrides_win(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    service = CapturingService()

    class Provider:
        async def close(self):
            return None

    async def fake_service(_settings):
        return service, Provider()

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setattr(cli_main, "_service", fake_service)

    result = CliRunner().invoke(
        cli_main.app,
        [
            "ask",
            "question",
            "--knowledge",
            "repo",
            "--knowledge-top-k",
            "5",
            "--knowledge-context-chars",
            "6000",
            "--knowledge-max-chunks-per-source",
            "2",
            "--max-tokens",
            "512",
        ],
    )

    assert result.exit_code == 0
    request = service.requests[0]
    assert request.knowledge.top_k == 5
    assert request.knowledge.context_max_chars == 6000
    assert request.knowledge.max_chunks_per_source == 2
    assert request.max_tokens == 512

    plain = CliRunner().invoke(
        cli_main.app,
        ["ask", "question", "--no-knowledge", "--max-tokens", "128"],
    )
    assert plain.exit_code == 0
    assert service.requests[1].knowledge is None
    assert service.requests[1].max_tokens == 128


class TimeoutService:
    async def chat(self, request, request_id: str):
        details = {"model": "qwen3:4b-instruct"}
        if request.knowledge is not None:
            details.update({"evidence_selected": 3, "context_chars": 4000})
        raise OrchestrationError("INFERENCE_TIMEOUT", "timeout", details)


def test_cli_timeout_guidance_distinguishes_plain_grounded_and_json(
    monkeypatch,
    tmp_path,
):
    settings = _settings(tmp_path)

    class Provider:
        async def close(self):
            return None

    async def fake_service(_settings, **_kwargs):
        return TimeoutService(), Provider()

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setattr(cli_main, "_service", fake_service)

    runner = CliRunner()
    plain = runner.invoke(cli_main.app, ["ask", "question", "--no-knowledge"])
    tools = runner.invoke(cli_main.app, ["ask", "question", "--no-knowledge", "--tools"])
    grounded = runner.invoke(cli_main.app, ["ask", "question", "--knowledge", "repo"])
    as_json = runner.invoke(cli_main.app, ["ask", "question", "--no-knowledge", "--json"])

    assert plain.exit_code == 1
    assert "Local inference timed out." in plain.output
    assert "grounded" not in plain.output.lower()
    assert "--knowledge-top-k" not in plain.output
    assert tools.exit_code == 1
    assert "Tool-assisted local inference timed out." in tools.output
    assert grounded.exit_code == 1
    assert "Grounded local inference timed out." in grounded.output
    assert "--knowledge-top-k" in grounded.output
    assert as_json.exit_code == 1
    assert '"code": "INFERENCE_TIMEOUT"' in as_json.output


def test_init_adopts_existing_collection_without_reembedding(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    provider = FakeProvider()
    repository = KnowledgeRepository(settings.storage.database_path)
    service = KnowledgeService(settings, repository, provider)
    collection = service.create_collection("example")
    root = tmp_path / "Einheri"
    root.mkdir()
    readme = root / "README.md"
    readme.write_text("Einheri prevents cloud cost underestimation.\n", encoding="utf-8")

    first = asyncio.run(service.index_path("example", root))
    requests_after_first_index = len(provider.embedding_requests)
    provider.embedding_requests.clear()

    class Provider:
        async def close(self):
            return None

    def fake_new_knowledge_service(_settings):
        return service, Provider()

    async def fake_knowledge_service(_settings):
        return service, Provider()

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setattr(cli_main, "_new_knowledge_service", fake_new_knowledge_service)
    monkeypatch.setattr(cli_main, "_knowledge_service", fake_knowledge_service)
    monkeypatch.setenv("EINHERI_INVOKE_CWD", str(root))

    result = CliRunner().invoke(cli_main.app, ["init", "--name", "example"])

    assert result.exit_code == 0
    collections = repository.list_collections()
    assert [item.name for item in collections] == ["example"]
    assert collections[0].collection_id == collection.collection_id
    status = repository.status("example")
    assert status["documents"] == first["documents_indexed"]
    assert status["chunks"] == first["chunks_created"]
    assert provider.embedding_requests == []
    assert requests_after_first_index > 0
    workspace_status = WorkspaceRepository(settings.storage.database_path).status("example")
    assert workspace_status["workspace"]["collection_id"] == collection.collection_id
    assert workspace_status["last_run"]["status"] == "completed"
    assert workspace_status["last_run"]["files_unchanged"] == 1
    assert workspace_status["last_run"]["embedding_batches"] == 0


def test_grounded_ask_refuses_stale_workspace_knowledge(monkeypatch, tmp_path):
    settings = _settings(tmp_path)
    provider = FakeProvider()
    repository = KnowledgeRepository(settings.storage.database_path)
    service = KnowledgeService(settings, repository, provider)
    collection = service.create_collection("stale-ask")
    root = tmp_path / "stale-ask"
    root.mkdir()
    note = root / "note.md"
    note.write_text("SKALD-681 original.\n", encoding="utf-8")
    asyncio.run(service.index_path("stale-ask", root))
    WorkspaceRepository(settings.storage.database_path).create_workspace(
        name="stale-ask",
        canonical_root=root,
        collection_id=collection.collection_id,
    )
    note.write_text("SKALD-682 changed.\n", encoding="utf-8")

    class Provider:
        async def close(self):
            return None

    def fake_new_knowledge_service(_settings):
        return service, Provider()

    monkeypatch.setattr(cli_main, "load_settings", lambda: settings)
    monkeypatch.setattr(cli_main, "_new_knowledge_service", fake_new_knowledge_service)
    monkeypatch.setenv("EINHERI_INVOKE_CWD", str(root))

    result = CliRunner().invoke(cli_main.app, ["ask", "What is the token?", "--json"])

    assert result.exit_code == 1
    assert "KNOWLEDGE_STALE" in result.output
    assert "ein index" in result.output
    assert "SKALD-682" not in result.output
