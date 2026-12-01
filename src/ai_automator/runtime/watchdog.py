"""Feed health watchdog and 08:55 IST pre-market Upstox feed readiness check."""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Literal

from pydantic import BaseModel

from ai_automator.config import RuntimeConfig
from ai_automator.market_calendar import nse_calendar


def _parse_hhmm(value: str) -> time:
    hh, mm = value.strip().split(":")
    return time(hour=int(hh), minute=int(mm))


class WatchdogEvent(BaseModel):
    kind: Literal["PREMARKET_CHECK", "FEED_DISCONNECTED", "FEED_RECOVERED"]
    timestamp: datetime
    message: str


class FeedWatchdog:
    """Monitors morning readiness ping and broker/feed outages (>30s)."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self._premarket_time = _parse_hhmm(config.premarket_ping_ist)
        self._last_premarket_date: date | None = None
        self._first_failure_at: datetime | None = None
        self._disconnect_alerted: bool = False

    def evaluate(self, now_ist: datetime, feed_ok: bool) -> list[WatchdogEvent]:
        events: list[WatchdogEvent] = []
        now_t = now_ist.timetz().replace(tzinfo=None)
        today = now_ist.date()

        weekday = nse_calendar().is_session(today)  # NSE session (weekends/holidays off)
        # alert on outages only around market hours (Upstox maintenance windows at night and
        # weekends are not actionable); state is still tracked so recovery is reported
        in_session = weekday and time(8, 45) <= now_t <= time(15, 45)

        # 1. Daily pre-market check (fires once per weekday, only before the close)
        if (
            weekday
            and self._premarket_time <= now_t <= time(15, 30)
            and self._last_premarket_date != today
        ):
            self._last_premarket_date = today
            status_txt = "OK" if feed_ok else "FAILED (check / refresh the Upstox access token)"
            events.append(
                WatchdogEvent(
                    kind="PREMARKET_CHECK",
                    timestamp=now_ist,
                    message=f"Pre-market Upstox feed check: {status_txt}",
                )
            )

        # 2. Outage duration tracking (>30s threshold) & recovery
        if not feed_ok:
            if self._first_failure_at is None:
                self._first_failure_at = now_ist
            elapsed = (now_ist - self._first_failure_at).total_seconds()
            if (
                in_session
                and not self._disconnect_alerted
                and elapsed >= self.config.feed_disconnect_alert_seconds
            ):
                self._disconnect_alerted = True
                events.append(
                    WatchdogEvent(
                        kind="FEED_DISCONNECTED",
                        timestamp=now_ist,
                        message=(
                            f"Upstox market-data feed unreachable for {elapsed:.0f}s "
                            f"(>= {self.config.feed_disconnect_alert_seconds}s)"
                        ),
                    )
                )
        else:
            if self._disconnect_alerted:
                events.append(
                    WatchdogEvent(
                        kind="FEED_RECOVERED",
                        timestamp=now_ist,
                        message="Upstox market-data feed connectivity recovered",
                    )
                )
            self._first_failure_at = None
            self._disconnect_alerted = False

        return events
