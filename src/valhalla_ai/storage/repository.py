from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from uuid import uuid4

from valhalla_ai.storage.database import connect, initialize
from valhalla_ai.telemetry.models import TelemetryRecord


class TelemetryRepository:
    def __init__(self, database_path: Path, log_content: bool = False) -> None:
        self.database_path = database_path
        self.log_content = log_content
        initialize(database_path)

    def record(self, telemetry: TelemetryRecord) -> None:
        prompt_content = telemetry.prompt_content if self.log_content else None
        response_content = telemetry.response_content if self.log_content else None
        metadata_json = json.dumps(telemetry.metadata or {}, separators=(",", ":"), sort_keys=True)
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO inference_requests (
                  request_id, created_at, profile, task_type, selected_alias, provider, model,
                  complexity_score, route_reason, forced_model, status, prompt_chars, message_count,
                  prompt_tokens, completion_tokens, total_tokens,
                  provider_latency_ms, total_latency_ms,
                  error_code, error_message, metadata_json, prompt_content, response_content
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    telemetry.request_id,
                    telemetry.created_at,
                    telemetry.profile,
                    telemetry.task_type,
                    telemetry.selected_alias,
                    telemetry.provider,
                    telemetry.model,
                    telemetry.complexity_score,
                    telemetry.route_reason,
                    telemetry.forced_model,
                    telemetry.status,
                    telemetry.prompt_chars,
                    telemetry.message_count,
                    telemetry.prompt_tokens,
                    telemetry.completion_tokens,
                    telemetry.total_tokens,
                    telemetry.provider_latency_ms,
                    telemetry.total_latency_ms,
                    telemetry.error_code,
                    telemetry.error_message,
                    metadata_json,
                    prompt_content,
                    response_content,
                ),
            )

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT request_id, created_at, profile, task_type, selected_alias, provider, model,
                       complexity_score, route_reason, forced_model, status, prompt_chars,
                       message_count, prompt_tokens, completion_tokens, total_tokens,
                       provider_latency_ms, total_latency_ms, error_code, error_message,
                       metadata_json
                FROM inference_requests
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def record_attempt(self, attempt: dict[str, Any]) -> None:
        initialize(self.database_path)
        with connect(self.database_path) as connection:
            connection.execute(
                """
                INSERT INTO ai_attempts (
                  attempt_id, request_id, sequence, created_at, execution_mode, route_trigger,
                  provider, model_alias, provider_model, is_cloud, status, prompt_tokens,
                  completion_tokens, total_tokens, estimated_cost_usd,
                  provider_reported_cost_usd, actual_cost_usd, reserved_cost_usd,
                  budget_mode, reservation_basis, budget_signal,
                  provider_request_id, latency_ms, error_code
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt["attempt_id"],
                    attempt["request_id"],
                    attempt["sequence"],
                    attempt["created_at"],
                    attempt["execution_mode"],
                    attempt.get("route_trigger"),
                    attempt["provider"],
                    attempt["model_alias"],
                    attempt.get("provider_model"),
                    1 if attempt["is_cloud"] else 0,
                    attempt["status"],
                    attempt.get("prompt_tokens"),
                    attempt.get("completion_tokens"),
                    attempt.get("total_tokens"),
                    _serialize_money(attempt.get("estimated_cost_usd")),
                    _serialize_money(attempt.get("provider_reported_cost_usd")),
                    _serialize_money(attempt.get("actual_cost_usd")),
                    _serialize_money(attempt.get("reserved_cost_usd")),
                    attempt.get("budget_mode"),
                    attempt.get("reservation_basis"),
                    attempt.get("budget_signal"),
                    attempt.get("provider_request_id"),
                    attempt.get("latency_ms"),
                    attempt.get("error_code"),
                ),
            )

    def attempts_for_request(self, request_id: str) -> list[dict[str, Any]]:
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT sequence, provider, model_alias, provider_model, is_cloud, status,
                       prompt_tokens, completion_tokens, total_tokens,
                       provider_reported_cost_usd, actual_cost_usd, reserved_cost_usd,
                       provider_request_id, latency_ms, error_code
                FROM ai_attempts
                WHERE request_id = ?
                ORDER BY sequence ASC
                """,
                (request_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def usage_summary(self, days: int = 7) -> dict[str, Any]:
        since = (datetime.now(UTC) - timedelta(days=days)).isoformat()
        with connect(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT provider, model_alias, is_cloud, status,
                       COUNT(*) AS count,
                       SUM(COALESCE(prompt_tokens, 0)) AS prompt_tokens,
                       SUM(COALESCE(completion_tokens, 0)) AS completion_tokens,
                       SUM(COALESCE(total_tokens, 0)) AS total_tokens,
                       SUM(COALESCE(actual_cost_usd, 0)) AS actual_cost_usd,
                       SUM(COALESCE(reserved_cost_usd, 0)) AS reserved_cost_usd,
                       AVG(latency_ms) AS avg_latency_ms
                FROM ai_attempts
                WHERE created_at >= ?
                GROUP BY provider, model_alias, is_cloud, status
                ORDER BY provider, model_alias, status
                """,
                (since,),
            ).fetchall()
        return {"days": days, "attempts": [dict(row) for row in rows]}


@dataclass(frozen=True)
class BudgetReservation:
    reservation_id: str
    request_id: str
    model_alias: str
    amount_usd: Decimal
    remaining_daily_usd: Decimal


@dataclass(frozen=True)
class BudgetSettlement:
    charged_usd: Decimal
    estimate_breached: bool


class BudgetRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        initialize(database_path)

    def summary(self, daily_limit_usd: Decimal, per_request_usd: Decimal) -> dict[str, float]:
        spent, active = self._daily_spend_and_active()
        return {
            "daily_limit_usd": _to_public_money(daily_limit_usd),
            "per_request_limit_usd": _to_public_money(per_request_usd),
            "spent_today_usd": _to_public_money(spent),
            "active_reservations_usd": _to_public_money(active),
            "remaining_usd": _to_public_money(max(Decimal("0"), daily_limit_usd - spent - active)),
        }

    def preview(
        self,
        *,
        model_alias: str,
        reservation_usd: Decimal,
        daily_limit_usd: Decimal,
        per_request_usd: Decimal,
        mode: str,
        reservation_basis: str,
    ) -> dict[str, Any]:
        _reject_negative(reservation_usd, "reservation_usd")
        _reject_negative(daily_limit_usd, "daily_limit_usd")
        _reject_negative(per_request_usd, "per_request_usd")
        spent, active = self._daily_spend_and_active()
        allowed = (
            reservation_usd <= per_request_usd
            and spent + active + reservation_usd <= daily_limit_usd
        )
        return {
            "allowed": allowed,
            "reservation_usd": _to_public_money(reservation_usd),
            "remaining_daily_usd": _to_public_money(
                max(Decimal("0"), daily_limit_usd - spent - active - reservation_usd)
            ),
            "model_alias": model_alias,
            "mode": mode,
            "reservation_basis": reservation_basis,
        }

    def reserve(
        self,
        *,
        request_id: str,
        model_alias: str,
        reservation_usd: Decimal,
        daily_limit_usd: Decimal,
        per_request_usd: Decimal,
    ) -> BudgetReservation:
        _reject_negative(reservation_usd, "reservation_usd")
        _reject_negative(daily_limit_usd, "daily_limit_usd")
        _reject_negative(per_request_usd, "per_request_usd")
        if reservation_usd > per_request_usd:
            raise BudgetExceeded("Reservation exceeds per-request cloud budget")
        now = datetime.now(UTC)
        utc_day = now.date().isoformat()
        reservation_id = str(uuid4())
        with connect(self.database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            spent, active = self._daily_spend_and_active(connection, utc_day)
            if spent + active + reservation_usd > daily_limit_usd:
                raise BudgetExceeded("Daily cloud budget exceeded")
            connection.execute(
                """
                INSERT INTO cloud_budget_reservations (
                  reservation_id, request_id, created_at, utc_day, model_alias,
                  amount_usd, status, settled_amount_usd
                )
                VALUES (?, ?, ?, ?, ?, ?, 'active', 0)
                """,
                (
                    reservation_id,
                    request_id,
                    now.isoformat(),
                    utc_day,
                    model_alias,
                    str(reservation_usd),
                ),
            )
            connection.execute(
                """
                INSERT INTO cloud_budget_ledger (
                  entry_id, request_id, reservation_id, created_at, utc_day, entry_type,
                  amount_usd, model_alias, status
                )
                VALUES (?, ?, ?, ?, ?, 'reservation', ?, ?, 'active')
                """,
                (
                    str(uuid4()),
                    request_id,
                    reservation_id,
                    now.isoformat(),
                    utc_day,
                    str(reservation_usd),
                    model_alias,
                ),
            )
            remaining = daily_limit_usd - spent - active - reservation_usd
        return BudgetReservation(
            reservation_id, request_id, model_alias, reservation_usd, remaining
        )

    def settle(
        self,
        reservation: BudgetReservation,
        *,
        attempt_id: str,
        actual_cost_usd: Decimal | None,
        success: bool,
    ) -> BudgetSettlement:
        if actual_cost_usd is not None:
            _reject_negative(actual_cost_usd, "actual_cost_usd")
        charged = actual_cost_usd if actual_cost_usd is not None else reservation.amount_usd
        if not success and actual_cost_usd is None:
            charged = Decimal("0")
        estimate_breached = actual_cost_usd is not None and actual_cost_usd > reservation.amount_usd
        now = datetime.now(UTC)
        utc_day = now.date().isoformat()
        with connect(self.database_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            status = "settled" if charged > 0 else "released"
            connection.execute(
                """
                UPDATE cloud_budget_reservations
                SET status = ?, settled_amount_usd = ?
                WHERE reservation_id = ? AND status = 'active'
                """,
                (status, str(charged), reservation.reservation_id),
            )
            if charged > 0:
                connection.execute(
                    """
                    INSERT INTO cloud_budget_ledger (
                      entry_id, request_id, attempt_id, reservation_id, created_at, utc_day,
                      entry_type, amount_usd, model_alias, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'settlement', ?, ?, 'settled')
                    """,
                    (
                        str(uuid4()),
                        reservation.request_id,
                        attempt_id,
                        reservation.reservation_id,
                        now.isoformat(),
                        utc_day,
                        str(charged),
                        reservation.model_alias,
                    ),
                )
            released = max(Decimal("0"), reservation.amount_usd - charged)
            if released > 0:
                connection.execute(
                    """
                    INSERT INTO cloud_budget_ledger (
                      entry_id, request_id, attempt_id, reservation_id, created_at, utc_day,
                      entry_type, amount_usd, model_alias, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'release', ?, ?, 'released')
                    """,
                    (
                        str(uuid4()),
                        reservation.request_id,
                        attempt_id,
                        reservation.reservation_id,
                        now.isoformat(),
                        utc_day,
                        str(released),
                        reservation.model_alias,
                    ),
                )
            if estimate_breached:
                connection.execute(
                    """
                    INSERT INTO cloud_budget_ledger (
                      entry_id, request_id, attempt_id, reservation_id, created_at, utc_day,
                      entry_type, amount_usd, model_alias, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, 'budget_estimate_breach', ?, ?, 'warning')
                    """,
                    (
                        str(uuid4()),
                        reservation.request_id,
                        attempt_id,
                        reservation.reservation_id,
                        now.isoformat(),
                        utc_day,
                        str(charged - reservation.amount_usd),
                        reservation.model_alias,
                    ),
                )
        return BudgetSettlement(charged_usd=charged, estimate_breached=estimate_breached)

    def _daily_spend_and_active(
        self,
        connection: sqlite3.Connection | None = None,
        utc_day: str | None = None,
    ) -> tuple[Decimal, Decimal]:
        close_after = connection is None
        conn = connection or connect(self.database_path)
        try:
            day = utc_day or datetime.now(UTC).date().isoformat()
            spent = conn.execute(
                """
                SELECT COALESCE(SUM(settled_amount_usd), 0)
                FROM cloud_budget_reservations
                WHERE utc_day = ? AND status = 'settled'
                """,
                (day,),
            ).fetchone()[0]
            active = conn.execute(
                """
                SELECT COALESCE(SUM(amount_usd), 0)
                FROM cloud_budget_reservations
                WHERE utc_day = ? AND status = 'active'
                """,
                (day,),
            ).fetchone()[0]
            return _to_decimal(spent), _to_decimal(active)
        finally:
            if close_after:
                conn.close()


class BudgetExceeded(RuntimeError):
    pass


def _to_decimal(value: Any) -> Decimal:
    try:
        return Decimal(str(value or "0"))
    except InvalidOperation as exc:
        raise ValueError(f"invalid monetary value: {value}") from exc


def _reject_negative(value: Decimal, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name} cannot be negative")


def _to_public_money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.000001")))


def _serialize_money(value: Any) -> str | None:
    if value is None:
        return None
    return str(_to_decimal(value))


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    metadata = item.pop("metadata_json", None)
    item["metadata"] = json.loads(metadata) if metadata else {}
    return item
