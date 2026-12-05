"""From 2026-12-07 NSE index F&O (non-expiring) trades until 15:45 instead of 15:30, with the
cash closing auction moved to 15:30-15:40. Exit checks and recording must cover the new close."""

from __future__ import annotations

from datetime import date, datetime, time
from types import SimpleNamespace

import pytest

from ai_automator.data.provider import IST
from ai_automator.execution_models import QuoteTick
from ai_automator.market_calendar import fo_close_time
from ai_automator.runtime.live_runner import LiveTradingDaemon, is_market_recording_window
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator

OLD_DAY = date(2026, 12, 4)  # Friday, last session on the old timings
NEW_DAY = date(2026, 12, 7)  # Monday, first session on the new timings


def _at(d: date, hh: int, mm: int) -> datetime:
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST)


def test_fo_close_time_switches_on_2026_12_07() -> None:
    assert fo_close_time(OLD_DAY) == time(15, 30)
    assert fo_close_time(NEW_DAY) == time(15, 45)
    assert fo_close_time(date(2027, 3, 1)) == time(15, 45)


def test_recording_window_runs_to_five_minutes_after_the_fo_close() -> None:
    assert is_market_recording_window(_at(OLD_DAY, 15, 35)) is True
    assert is_market_recording_window(_at(OLD_DAY, 15, 36)) is False
    assert is_market_recording_window(_at(NEW_DAY, 15, 45)) is True
    assert is_market_recording_window(_at(NEW_DAY, 15, 50)) is True
    assert is_market_recording_window(_at(NEW_DAY, 15, 51)) is False
    assert is_market_recording_window(_at(NEW_DAY, 9, 5)) is False


def test_exit_alert_window_covers_the_new_close() -> None:
    in_window = LiveTradingDaemon._in_alert_window
    assert in_window(_at(OLD_DAY, 15, 30)) is True
    assert in_window(_at(OLD_DAY, 15, 31)) is False
    assert in_window(_at(NEW_DAY, 15, 40)) is True
    assert in_window(_at(NEW_DAY, 15, 45)) is True
    assert in_window(_at(NEW_DAY, 15, 46)) is False
    assert in_window(_at(NEW_DAY, 9, 14)) is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("now", "filled"),
    [(_at(OLD_DAY, 15, 40), False), (_at(NEW_DAY, 15, 40), True), (_at(NEW_DAY, 15, 50), False)],
)
async def test_index_ltp_spot_fallback_follows_the_fo_close(now: datetime, filled: bool) -> None:
    async def tick(symbol: str) -> QuoteTick:
        return QuoteTick(symbol=symbol, bid=0, ask=0, ltp=25_700.0)

    fake = SimpleNamespace(
        provider=SimpleNamespace(get_quote_tick=tick), _blind_spot_warned=set(), notifier=None
    )
    open_tracked = [
        SimpleNamespace(
            underlying="NIFTY", status="OPEN", invalidation_low=25_450.0, invalidation_high=None
        )
    ]
    spots: dict[str, float] = {}
    await TradingEngineOrchestrator._fill_missing_spots(fake, now, open_tracked, spots)
    assert (spots == {"NIFTY": 25_700.0}) is filled
