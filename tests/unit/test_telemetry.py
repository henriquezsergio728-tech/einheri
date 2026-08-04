from __future__ import annotations

from datetime import UTC, datetime

from valhalla_ai.storage.repository import TelemetryRepository
from valhalla_ai.telemetry.models import TelemetryRecord


def test_telemetry_persists_without_content_by_default(tmp_path):
    repo = TelemetryRepository(tmp_path / "ai.db", log_content=False)
    repo.record(
        TelemetryRecord(
            request_id="r1",
            created_at=datetime.now(UTC).isoformat(),
            profile="offline",
            task_type="explanation",
            selected_alias="local-fast",
            provider="ollama",
            model="qwen3:4b-instruct",
            complexity_score=1,
            route_reason="test",
            forced_model=None,
            status="success",
            prompt_chars=12,
            message_count=1,
            metadata={"project": "atw"},
            prompt_content="secret prompt",
            response_content="secret answer",
        )
    )
    rows = repo.recent(1)
    assert rows[0]["request_id"] == "r1"
    assert rows[0]["model"] == "qwen3:4b-instruct"
    assert rows[0]["metadata"] == {"project": "atw"}
    assert "prompt_content" not in rows[0]
