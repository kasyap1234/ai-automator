"""SQLite persistence for daily risk state, active positions, and execution audit logs."""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

from ai_automator.execution_models import ActivePosition, DailyRiskState


class RiskStateStore:
    """Durable SQLite store surviving mid-session restarts."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_risk_state (
                    trading_date TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS active_positions (
                    position_id TEXT PRIMARY KEY,
                    underlying TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS runtime_flags (
                    name TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS execution_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    status TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )

    def get_flag(self, name: str, default: str | None = None) -> str | None:
        """Operator state that must survive a restart (e.g. /pause)."""
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM runtime_flags WHERE name = ?", (name,)).fetchone()
        return row["value"] if row else default

    def set_flag(self, name: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runtime_flags (name, value) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value, "
                "updated_at = CURRENT_TIMESTAMP",
                (name, value),
            )

    def load_daily_state(self, trading_date: date) -> DailyRiskState:
        key = trading_date.isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM daily_risk_state WHERE trading_date = ?",
                (key,),
            ).fetchone()
        if row is None:
            return DailyRiskState(trading_date=trading_date)
        return DailyRiskState.model_validate_json(row["payload_json"])

    def save_daily_state(self, state: DailyRiskState) -> None:
        key = state.trading_date.isoformat()
        payload = state.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_risk_state (trading_date, payload_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(trading_date) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, payload),
            )

    def upsert_position(self, position: ActivePosition) -> None:
        payload = position.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO active_positions (
                    position_id, underlying, status, payload_json, updated_at
                )
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(position_id) DO UPDATE SET
                    underlying = excluded.underlying,
                    status = excluded.status,
                    payload_json = excluded.payload_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (position.position_id, position.underlying, position.status, payload),
            )

    def get_open_positions(self) -> list[ActivePosition]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM active_positions "
                "WHERE status = 'OPEN' ORDER BY updated_at"
            ).fetchall()
        return [ActivePosition.model_validate_json(r["payload_json"]) for r in rows]

    def mark_position_closed(self, position_id: str, realized_pnl_inr: float) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM active_positions WHERE position_id = ?",
                (position_id,),
            ).fetchone()
            if row is None:
                return
            pos = ActivePosition.model_validate_json(row["payload_json"])
            pos.status = "CLOSED"
            pos.realized_pnl_inr = round(pos.realized_pnl_inr + realized_pnl_inr, 2)
            conn.execute(
                """
                UPDATE active_positions
                SET status = 'CLOSED', payload_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE position_id = ?
                """,
                (pos.model_dump_json(), position_id),
            )
