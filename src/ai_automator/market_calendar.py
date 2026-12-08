"""NSE F&O (NFO) trading-session calendar.

Positional exits are defined in sessions ("the session before expiry", "10 sessions"), so a
weekend or exchange holiday must not count as one, and a full special session (the Sunday
Budget session) must. Sources, in order:

* ``refresh_from_upstox`` / ``load_cache``: Upstox's public market-holidays endpoint (no token),
  cached as JSON so a restart without network keeps the last list.
* ``_BUNDLED``: the published 2026 list, as Upstox returned it on 2026-12-01.
* Years with no published list: weekdays minus the fixed-date national holidays on which NSE
  always closes. Missing a movable holiday then makes a time exit one session late, so the
  daemon refreshes the list daily and logs a warning for such a year.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

logger = logging.getLogger(__name__)

# NFO closed (TRADING_HOLIDAY with NFO in closed_exchanges), 2026
_BUNDLED_HOLIDAYS = {
    date(2026, 1, 15), date(2026, 1, 26), date(2026, 3, 3), date(2026, 3, 26),
    date(2026, 3, 31), date(2026, 4, 3), date(2026, 4, 14), date(2026, 5, 1),
    date(2026, 5, 28), date(2026, 6, 26), date(2026, 9, 14), date(2026, 10, 2),
    date(2026, 10, 20), date(2026, 11, 10), date(2026, 11, 24), date(2026, 12, 25),
}  # fmt: skip
# Full-day NFO sessions on a weekend (the Diwali Muhurat evening session does not count:
# no 15:00 exit check can run in it)
# (Union Budget days: 2015-02-28 Sat, 2020-02-01 Sat, 2025-02-01 Sat, 2026-02-01 Sun)
_BUNDLED_SPECIAL = {date(2015, 2, 28), date(2020, 2, 1), date(2025, 2, 1), date(2026, 2, 1)}
_BUNDLED_YEARS = {2026}
# NSE has closed on these in every published year (when they fall on a weekday)
_FIXED_HOLIDAYS = {(1, 26), (5, 1), (8, 15), (10, 2), (12, 25)}


class TradingCalendar:
    def __init__(
        self,
        holidays: set[date] | None = None,
        special_sessions: set[date] | None = None,
        known_years: set[int] | None = None,
        observed: set[date] | None = None,
    ) -> None:
        # observed: exact session dates (e.g. the bhavcopy days of a backtest); authoritative
        # inside their range, the holiday list outside it
        self.observed = set(observed or ())
        self._obs_range = (min(self.observed), max(self.observed)) if self.observed else None
        self.holidays = set(_BUNDLED_HOLIDAYS if holidays is None else holidays)
        self.special = set(_BUNDLED_SPECIAL if special_sessions is None else special_sessions)
        self.known_years = set(_BUNDLED_YEARS if known_years is None else known_years)
        self._warned: set[int] = set()

    def is_session(self, d: date) -> bool:
        if self._obs_range and self._obs_range[0] <= d <= self._obs_range[1]:
            # a weekend session missing from the data still counted as a session live
            return d in self.observed or d in self.special
        if d in self.special:
            return True
        if d.weekday() >= 5 or d in self.holidays:
            return False
        if d.year not in self.known_years:
            if d.year not in self._warned:
                self._warned.add(d.year)
                logger.warning(
                    "No NSE holiday list for %d; using weekdays minus fixed national holidays",
                    d.year,
                )
            return (d.month, d.day) not in _FIXED_HOLIDAYS
        return True

    def sessions_in(self, start: date, end: date) -> int:
        """Sessions s with start <= s < end (``numpy.busday_count`` semantics)."""
        n = 0
        d = start
        while d < end:
            n += self.is_session(d)
            d += timedelta(days=1)
        return n

    def next_session(self, d: date) -> date:
        x = d + timedelta(days=1)
        for _ in range(31):
            if self.is_session(x):
                return x
            x += timedelta(days=1)
        return x

    def expiry_exit_due(self, today: date, expiry: date, days_before: int) -> bool:
        """``days_before`` stays a calendar-day threshold, enforced on sessions: exit at the
        last session with at least that many days left. A threshold day that is a weekend or
        holiday moves the exit to the session before it, never after (a Monday expiry with
        ``days_before=1`` exits on Friday, not at Monday's open)."""
        if (expiry - today).days <= days_before:
            return True
        return (expiry - self.next_session(today)).days < days_before

    def merge_upstox(self, rows: list[dict]) -> None:
        """Merge Upstox ``/v2/market/holidays`` rows (replaces the years they cover)."""
        years = {date.fromisoformat(r["date"]).year for r in rows if r.get("date")}
        if not years:
            return
        self.holidays = {d for d in self.holidays if d.year not in years}
        self.special = {d for d in self.special if d.year not in years}
        for r in rows:
            d = date.fromisoformat(r["date"])
            if "NFO" in (r.get("closed_exchanges") or []):
                self.holidays.add(d)
                continue
            for o in r.get("open_exchanges") or []:
                if o.get("exchange") != "NFO" or d.weekday() < 5:
                    continue
                start = datetime.fromtimestamp(o["start_time"] / 1000, tz=_IST)
                end = datetime.fromtimestamp(o["end_time"] / 1000, tz=_IST)
                if (start.hour, start.minute) <= (9, 15) and (end.hour, end.minute) >= (15, 30):
                    self.special.add(d)
        self.known_years |= years


_IST = ZoneInfo("Asia/Kolkata")
_CALENDAR = TradingCalendar()


def nse_calendar() -> TradingCalendar:
    return _CALENDAR


# NSE closing-session timings. Until 2026-12-04 the cash-market closing auction ran
# 15:15-15:30 and F&O closed at 15:30. From 2026-12-07 (NSE circulars of 2026-11-06, after
# SEBI's 2026-10-15 review) the auction runs 15:30-15:40 and non-expiring index F&O trades
# until 15:45; index contracts expiring that day still stop at 15:30. Index values stay
# constant during the auction (no continuous trading in the constituents) while options keep
# trading, so near the close option quotes are live but the index is not.
FO_CLOSE_EXTENSION_START = date(2026, 12, 7)


def fo_close_time(d: date) -> time:
    """Last trading minute of non-expiring index F&O contracts on session date ``d``."""
    return time(15, 45) if d >= FO_CLOSE_EXTENSION_START else time(15, 30)


def load_cache(path: str | Path) -> None:
    p = Path(path)
    if not p.exists():
        return
    try:
        _CALENDAR.merge_upstox(json.loads(p.read_text()))
    except Exception as exc:  # a corrupt cache must not stop the daemon
        logger.warning("Ignoring unreadable holiday cache %s: %s", p, exc)


def refresh_from_upstox(base_url: str, cache_path: str | Path, timeout: float = 15.0) -> bool:
    """Fetch this year's list (public endpoint) and cache it. False on any failure."""
    try:
        resp = httpx.get(
            f"{base_url.rstrip('/')}/v2/market/holidays",
            headers={"Accept": "application/json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        rows = resp.json().get("data") or []
        if not rows:
            return False
        _CALENDAR.merge_upstox(rows)
        p = Path(cache_path)
        cached: list[dict] = []
        if p.exists():
            try:
                cached = json.loads(p.read_text())
            except Exception:
                cached = []
        years = {r["date"][:4] for r in rows}
        merged = [r for r in cached if r.get("date", "")[:4] not in years] + rows
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(merged))
        tmp.replace(p)
        return True
    except Exception as exc:
        logger.warning("NSE holiday refresh failed (using cached/bundled list): %s", exc)
        return False
