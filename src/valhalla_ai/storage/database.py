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
"""


def connect(database_path: Path) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize(database_path: Path) -> None:
    with connect(database_path) as connection:
        connection.executescript(SCHEMA)


def check_writable(database_path: Path) -> bool:
    try:
        initialize(database_path)
        with connect(database_path) as connection:
            connection.execute("PRAGMA user_version")
        return True
    except sqlite3.Error:
        return False
