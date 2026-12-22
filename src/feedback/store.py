from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import pandas as pd


class FeedbackStore:
    """SQLite store for prediction logging, delayed outcome joining, and model history."""

    def __init__(self, db_path: str | Path = "data/risk_system.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    application_id TEXT PRIMARY KEY,
                    scored_at TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    probability REAL NOT NULL,
                    risk_band TEXT NOT NULL,
                    model_version TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS outcomes (
                    application_id TEXT PRIMARY KEY,
                    outcome_date TEXT NOT NULL,
                    default_12m INTEGER NOT NULL,
                    approved INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    action TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    approved_by TEXT
                )
                """
            )

    def log_prediction(
        self,
        application_id: str,
        features: dict[str, Any],
        probability: float,
        risk_band: str,
        model_version: str,
        scored_at: str | None = None,
    ) -> None:
        ts = scored_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO predictions
                (application_id, scored_at, features_json, probability, risk_band, model_version)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (application_id, ts, json.dumps(features), float(probability), risk_band, model_version),
            )

    def log_outcome(
        self,
        application_id: str,
        default_12m: int,
        outcome_date: str | None = None,
        approved: int = 1,
    ) -> None:
        ts = outcome_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO outcomes (application_id, outcome_date, default_12m, approved)
                VALUES (?, ?, ?, ?)
                """,
                (application_id, ts, int(default_12m), int(approved)),
            )

    def get_joined_feedback(self) -> pd.DataFrame:
        """Join predictions to confirmed outcomes."""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT p.application_id, p.scored_at, p.features_json, p.probability,
                       p.risk_band, p.model_version, o.outcome_date, o.default_12m, o.approved
                FROM predictions p
                INNER JOIN outcomes o ON p.application_id = o.application_id
                ORDER BY p.scored_at ASC
                """,
                conn,
            )
        return df

    def log_model_event(
        self,
        model_version: str,
        action: str,
        metrics: dict[str, Any],
        approved_by: str | None = None,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO model_history (recorded_at, model_version, action, metrics_json, approved_by)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, model_version, action, json.dumps(metrics), approved_by),
            )

    def get_model_history(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM model_history ORDER BY id DESC", conn)
