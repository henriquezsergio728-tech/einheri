from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS inference_requests (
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
);

CREATE INDEX IF NOT EXISTS idx_inference_requests_created_at
ON inference_requests(created_at DESC);

CREATE TABLE IF NOT EXISTS ai_attempts (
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
  provider_reported_cost_usd real,
  actual_cost_usd real,
  reserved_cost_usd real,
  budget_mode text,
  reservation_basis text,
  budget_signal text,
  provider_request_id text,
  latency_ms integer,
  error_code text
);

CREATE INDEX IF NOT EXISTS idx_ai_attempts_request_id
ON ai_attempts(request_id, sequence);

CREATE TABLE IF NOT EXISTS cloud_budget_reservations (
  reservation_id text PRIMARY KEY,
  request_id text NOT NULL,
  created_at text NOT NULL,
  utc_day text NOT NULL,
  model_alias text NOT NULL,
  amount_usd real NOT NULL,
  status text NOT NULL,
  settled_amount_usd real NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_cloud_budget_reservations_day
ON cloud_budget_reservations(utc_day, status);

CREATE TABLE IF NOT EXISTS cloud_budget_ledger (
  entry_id text PRIMARY KEY,
  request_id text NOT NULL,
  attempt_id text,
  reservation_id text,
  created_at text NOT NULL,
  utc_day text NOT NULL,
  entry_type text NOT NULL,
  amount_usd real NOT NULL,
  model_alias text,
  status text NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cloud_budget_ledger_day
ON cloud_budget_ledger(utc_day, created_at DESC);
"""


def connect(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def initialize(database_path: Path) -> None:
    with connect(database_path) as connection:
        connection.executescript(SCHEMA)
        _migrate(connection)


def _migrate(connection: sqlite3.Connection) -> None:
    _add_missing_columns(
        connection,
        "inference_requests",
        {
            "prompt_content": "text",
            "response_content": "text",
        },
    )
    _add_missing_columns(
        connection,
        "ai_attempts",
        {
            "provider_reported_cost_usd": "real",
            "budget_mode": "text",
            "reservation_basis": "text",
            "budget_signal": "text",
        },
    )


def _add_missing_columns(
    connection: sqlite3.Connection,
    table_name: str,
    columns: dict[str, str],
) -> None:
    existing = {
        row["name"] for row in connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    }
    for column_name, column_type in columns.items():
        if column_name not in existing:
            connection.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")


def check_writable(database_path: Path) -> bool:
    try:
        initialize(database_path)
        with connect(database_path) as connection:
            connection.execute("PRAGMA user_version")
        return True
    except sqlite3.Error:
        return False
