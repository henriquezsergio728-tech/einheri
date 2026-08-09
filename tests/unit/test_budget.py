from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from valhalla_ai.storage.database import initialize
from valhalla_ai.storage.repository import BudgetExceeded, BudgetRepository, TelemetryRepository


def test_phase_1_database_migration_preserves_history(tmp_path):
    database = tmp_path / "phase1.db"
    with sqlite3.connect(database) as connection:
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
              metadata_json text
            )
            """
        )
        connection.execute(
            """
            INSERT INTO inference_requests (
              request_id, created_at, profile, selected_alias, provider, model,
              complexity_score, route_reason, status, prompt_chars, message_count
            )
            VALUES ('phase1-row', '2026-08-05T00:00:00+00:00', 'offline',
                    'local-fast', 'ollama', 'qwen3:4b-instruct', 1, 'test',
                    'success', 2, 1)
            """
        )

    initialize(database)
    initialize(database)

    repo = TelemetryRepository(database)
    rows = repo.recent(10)
    assert rows[0]["request_id"] == "phase1-row"
    with sqlite3.connect(database) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(ai_attempts)").fetchall()
        }
    assert {"ai_attempts", "cloud_budget_reservations", "cloud_budget_ledger"} <= tables
    assert {
        "provider_reported_cost_usd",
        "budget_mode",
        "reservation_basis",
        "budget_signal",
    } <= columns


def test_concurrent_budget_reservations_allow_exactly_one(tmp_path):
    repo = BudgetRepository(tmp_path / "budget.db")

    def reserve(index: int) -> str:
        try:
            repo.reserve(
                request_id=f"r{index}",
                model_alias="cloud-fast",
                reservation_usd=Decimal("0.06"),
                daily_limit_usd=Decimal("0.10"),
                per_request_usd=Decimal("0.10"),
            )
            return "ok"
        except BudgetExceeded:
            return "CLOUD_BUDGET_EXCEEDED"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, [1, 2]))

    assert results.count("ok") == 1
    assert results.count("CLOUD_BUDGET_EXCEEDED") == 1
    summary = repo.summary(Decimal("0.10"), Decimal("0.10"))
    assert summary["active_reservations_usd"] == 0.06


def test_budget_settlement_paths_and_actual_cost_above_reservation(tmp_path):
    repo = BudgetRepository(tmp_path / "budget.db")
    reservation = repo.reserve(
        request_id="unknown-cost",
        model_alias="cloud-fast",
        reservation_usd=Decimal("0.05"),
        daily_limit_usd=Decimal("1"),
        per_request_usd=Decimal("1"),
    )
    assert repo.settle(
        reservation,
        attempt_id="a1",
        actual_cost_usd=None,
        success=True,
    ).charged_usd == Decimal("0.05")

    failure = repo.reserve(
        request_id="pre-provider-failure",
        model_alias="cloud-fast",
        reservation_usd=Decimal("0.05"),
        daily_limit_usd=Decimal("1"),
        per_request_usd=Decimal("1"),
    )
    assert repo.settle(
        failure,
        attempt_id="a2",
        actual_cost_usd=None,
        success=False,
    ).charged_usd == Decimal("0")

    below = repo.reserve(
        request_id="below",
        model_alias="cloud-fast",
        reservation_usd=Decimal("0.05"),
        daily_limit_usd=Decimal("1"),
        per_request_usd=Decimal("1"),
    )
    below_settlement = repo.settle(
        below, attempt_id="a3", actual_cost_usd=Decimal("0.01"), success=True
    )
    assert below_settlement.charged_usd == Decimal("0.01")
    assert below_settlement.estimate_breached is False

    above = repo.reserve(
        request_id="above",
        model_alias="cloud-fast",
        reservation_usd=Decimal("0.05"),
        daily_limit_usd=Decimal("1"),
        per_request_usd=Decimal("1"),
    )
    above_settlement = repo.settle(
        above, attempt_id="a4", actual_cost_usd=Decimal("0.07"), success=True
    )
    assert above_settlement.charged_usd == Decimal("0.07")
    assert above_settlement.estimate_breached is True

    with sqlite3.connect(repo.database_path) as connection:
        signal = connection.execute(
            """
            SELECT entry_type FROM cloud_budget_ledger
            WHERE request_id = 'above' AND entry_type = 'budget_estimate_breach'
            """
        ).fetchone()
    assert signal is not None


def test_negative_monetary_inputs_are_rejected(tmp_path):
    repo = BudgetRepository(tmp_path / "budget.db")
    with pytest.raises(ValueError):
        repo.reserve(
            request_id="bad",
            model_alias="cloud-fast",
            reservation_usd=Decimal("-0.01"),
            daily_limit_usd=Decimal("1"),
            per_request_usd=Decimal("1"),
        )
    reservation = repo.reserve(
        request_id="good",
        model_alias="cloud-fast",
        reservation_usd=Decimal("0.01"),
        daily_limit_usd=Decimal("1"),
        per_request_usd=Decimal("1"),
    )
    with pytest.raises(ValueError):
        repo.settle(reservation, attempt_id="a1", actual_cost_usd=Decimal("-0.01"), success=True)


def test_utc_day_rollover_excludes_previous_day_reservations(tmp_path):
    repo = BudgetRepository(tmp_path / "budget.db")
    yesterday = (datetime.now(UTC) - timedelta(days=1)).date().isoformat()
    with sqlite3.connect(repo.database_path) as connection:
        connection.execute(
            """
            INSERT INTO cloud_budget_reservations (
              reservation_id, request_id, created_at, utc_day, model_alias,
              amount_usd, status, settled_amount_usd
            )
            VALUES ('old', 'old-request', '2026-08-04T00:00:00+00:00', ?,
                    'cloud-fast', 0.90, 'settled', 0.90)
            """,
            (yesterday,),
        )

    summary = repo.summary(Decimal("1"), Decimal("1"))
    assert summary["spent_today_usd"] == 0
