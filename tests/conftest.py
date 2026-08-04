from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.fakes import FakeProvider
from valhalla_ai.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = Settings()
    data.storage.database_path = tmp_path / "ai.db"
    return data


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()
