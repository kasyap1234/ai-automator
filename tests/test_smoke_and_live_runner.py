"""Tests for smoke-test CLI and LiveSessionRecorderLoop."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ai_automator.cli import main as cli_main
from ai_automator.config import AppConfig
from ai_automator.data.provider import IST
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.runtime.live_runner import (
    LiveSessionRecorderLoop,
    LiveTradingDaemon,
    build_sample_smoke_recording,
    is_market_recording_window,
)


def test_cli_smoke_test_mock_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli_main(
        [
            "smoke-test",
            "--backend",
            "mock",
            "--work-dir",
            str(tmp_path / "smoke_work"),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["decision_status"] == "PLAN_READY"
    assert payload["research_calls"] == 1
    assert payload["risk_approved"] is True
    assert payload["approved_lots"] >= 1
    assert payload["advisory_count"] == 1
    assert payload["advisory_verdict"] == "TAKE_TRADE"
    assert list((tmp_path / "smoke_work" / "charts").rglob("*.png"))


@pytest.mark.asyncio
async def test_live_session_recorder_loop_captures_parquet(tmp_path: Path) -> None:
    src_dir, as_of = build_sample_smoke_recording(tmp_path / "src_rec")
    provider = ParquetReplayProvider(src_dir, clock=ReplayClock(as_of))

    out_dir = tmp_path / "captured"
    loop = LiveSessionRecorderLoop(provider=provider, session_dir=out_dir, interval_seconds=60)
    stats = await loop.record_once(now_ist=as_of)

    assert stats["universe"] == 5
    assert stats["candle_rows"] > 0
    assert stats["option_chains"] == 5
    assert (out_dir / "universe.json").exists()
    assert (out_dir / "candles.parquet").exists()
    assert (out_dir / "option_chains.parquet").exists()
    assert (out_dir / "breadth.parquet").exists()


def test_is_market_recording_window() -> None:
    assert is_market_recording_window(datetime(2026, 11, 26, 9, 15, tzinfo=IST)) is True
    assert is_market_recording_window(datetime(2026, 11, 26, 15, 30, tzinfo=IST)) is True
    assert is_market_recording_window(datetime(2026, 11, 26, 8, 55, tzinfo=IST)) is False
    assert is_market_recording_window(datetime(2026, 11, 26, 15, 45, tzinfo=IST)) is False
    assert is_market_recording_window(datetime(2026, 11, 28, 12, 0, tzinfo=IST)) is False


@pytest.mark.asyncio
async def test_live_session_recorder_rotates_dates_and_survives_symbol_errors(
    tmp_path: Path,
) -> None:
    src_dir, as_of = build_sample_smoke_recording(tmp_path / "src_rec")
    base_provider = ParquetReplayProvider(src_dir, clock=ReplayClock(as_of))

    class FlakyProvider:
        def __init__(self, inner: ParquetReplayProvider) -> None:
            self.inner = inner

        async def get_fno_universe(self):
            return await self.inner.get_fno_universe()

        async def get_candles(self, symbol, timeframe, limit=200, as_of=None):
            if symbol == "TCS":
                raise RuntimeError("Simulated upstream failure for TCS")
            return await self.inner.get_candles(symbol, timeframe, limit=limit, as_of=as_of)

        async def get_available_expiries(self, underlying, as_of=None):
            return await self.inner.get_available_expiries(underlying, as_of=as_of)

        async def get_option_chain(self, underlying, expiry, as_of=None):
            return await self.inner.get_option_chain(underlying, expiry, as_of=as_of)

        async def get_market_breadth(self, as_of=None):
            return await self.inner.get_market_breadth(as_of=as_of)

    root = tmp_path / "recordings_root"
    loop = LiveSessionRecorderLoop(
        provider=FlakyProvider(base_provider),  # type: ignore[arg-type]
        recordings_root=root,
        interval_seconds=60,
    )
    stats = await loop.record_once(now_ist=as_of)
    day_dir = root / as_of.strftime("%Y-%m-%d")

    assert stats["universe"] == 5
    assert stats["errors"] == 4  # 4 timeframes failed for TCS
    assert stats["option_chains"] == 5
    assert (day_dir / "universe.json").exists()
    assert (day_dir / "candles.parquet").exists()


@pytest.mark.asyncio
async def test_live_trading_daemon_survives_failed_startup_and_skips_weekend() -> None:
    stop = asyncio.Event()

    async def _step_and_stop(*args, **kwargs):
        stop.set()

    mock_orch = SimpleNamespace(
        startup_check=AsyncMock(side_effect=RuntimeError("Upstox offline")),
        provider=SimpleNamespace(ping=AsyncMock(return_value=False)),
        check_watchdog=AsyncMock(side_effect=_step_and_stop),
        check_advisory_alerts=AsyncMock(return_value=[]),
        run_decision_cycle=AsyncMock(),
        paused_entries=False,
    )
    daemon = LiveTradingDaemon(
        orchestrator=mock_orch,  # type: ignore[arg-type]
        config=AppConfig(),
        telegram_notifier=None,
    )
    await daemon.run(stop_event=stop)

    assert daemon._startup_reconciled is False
    mock_orch.check_watchdog.assert_awaited_once()
    # Saturday 10:00 IST should never trigger 15m close decision slot
    assert daemon._is_15m_close_slot(datetime(2026, 11, 28, 10, 0, tzinfo=IST)) is False
    # Outside configured entry window (default 09:30-14:30) should not invoke AI
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 9, 15, tzinfo=IST)) is False
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 14, 45, tzinfo=IST)) is False
    # Thursday 10:00 IST triggers once per slot, after the bar has settled
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 10, 0, 5, tzinfo=IST)) is False
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 10, 0, 25, tzinfo=IST)) is True
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 10, 0, 30, tzinfo=IST)) is False
    # a slot delayed by a slow cycle / restart still runs once, decided as of its boundary
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 10, 17, 0, tzinfo=IST)) is True
    assert daemon._due_decision_time == datetime(2026, 11, 26, 10, 15, 20, tzinfo=IST)
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 10, 35, 47, tzinfo=IST)) is True
    assert daemon._due_decision_time == datetime(2026, 11, 26, 10, 30, 20, tzinfo=IST)
    # ...but not once the next slot is about due
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 10, 59, 30, tzinfo=IST)) is False
    # on time: decided at the real clock
    assert daemon._is_15m_close_slot(datetime(2026, 11, 26, 11, 15, 25, tzinfo=IST)) is True
    assert daemon._due_decision_time == datetime(2026, 11, 26, 11, 15, 25, tzinfo=IST)
