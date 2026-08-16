from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from einheri.config import Settings
from einheri.mcp_gateway.tools import close_mcp_runtime_sessions
from tests.fixtures.fakes import FakeProvider


@pytest.fixture(autouse=True)
def close_mcp_sessions_after_test():
    yield
    asyncio.run(close_mcp_runtime_sessions())


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = Settings()
    data.storage.database_path = tmp_path / "ai.db"
    return data


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()
