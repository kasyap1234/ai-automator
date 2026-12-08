"""Live market-hours advisory daemon and live session recorder."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time as _time
from datetime import date, datetime, time, timedelta
from pathlib import Path

import httpx

from ai_automator.config import AppConfig
from ai_automator.data.provider import IST, MarketDataProvider
from ai_automator.data.recorder import SessionRecorder
from ai_automator.interfaces.telegram import TelegramNotifier
from ai_automator.market_calendar import (
    fo_close_time,
    load_cache,
    nse_calendar,
    refresh_from_upstox,
)
from ai_automator.models import (
    UnderlyingUniverseItem,
)
from ai_automator.runtime.orchestrator import INDEX_SYMBOLS, TradingEngineOrchestrator

logger = logging.getLogger(__name__)


def recording_window_end(d: date) -> time:
    """End of the data capture window: 5 minutes after the F&O close (15:35, from
    2026-12-07 15:50), so the closing option quotes are recorded."""
    close = datetime.combine(d, fo_close_time(d))
    return (close + timedelta(minutes=5)).time()


def is_market_recording_window(now_ist: datetime) -> bool:
    """Return True during the NSE session data capture window (09:10 to 5 min after the
    F&O close, IST)."""
    if not nse_calendar().is_session(now_ist.date()):
        return False
    t = now_ist.timetz().replace(tzinfo=None)
    return time(9, 10) <= t <= recording_window_end(now_ist.date())


class LiveSessionRecorderLoop:
    """Periodically captures live Upstox F&O data into Parquet for Replay Mode."""

    def __init__(
        self,
        provider: MarketDataProvider,
        session_dir: Path | str | None = None,
        interval_seconds: int = 300,
        recordings_root: Path | str | None = None,
        symbol_delay_seconds: float = 0.0,
        symbols: list[str] | None = None,
        include_breadth: bool = True,
    ) -> None:
        if session_dir is None and recordings_root is None:
            raise ValueError("Either session_dir or recordings_root must be provided")
        self.provider = provider
        self.session_dir = Path(session_dir) if session_dir else None
        self.recordings_root = Path(recordings_root) if recordings_root else None
        self.recorder = SessionRecorder(self.session_dir) if self.session_dir else None
        self.interval_seconds = interval_seconds
        self.symbol_delay_seconds = symbol_delay_seconds
        self.symbols = {s.upper() for s in symbols} if symbols else None
        self.include_breadth = include_breadth
        self._active_date: date | None = None
        self._dated_recorder: SessionRecorder | None = None

    def _recorder_for(self, ts: datetime) -> SessionRecorder:
        if self.recordings_root is not None:
            day = ts.date()
            if self._dated_recorder is None or self._active_date != day:
                self._active_date = day
                # part files are merged at the first idle tick after the recording window,
                # never in-session
                self._dated_recorder = SessionRecorder(
                    self.recordings_root / day.strftime("%Y-%m-%d"), chain_parts=True
                )
            return self._dated_recorder
        assert self.recorder is not None
        return self.recorder

    def consolidate_recordings(self) -> int:
        """Merge per-flush option-chain part files into each day's option_chains.parquet
        (run outside market hours: it loads a whole day of chains at once)."""
        if self.recordings_root is None or not self.recordings_root.exists():
            return 0
        merged = 0
        for parts in sorted(self.recordings_root.glob("*/option_chains.parts")):
            try:
                rows = SessionRecorder(parts.parent).consolidate_chain_parts()
                merged += 1
                logger.info("Consolidated %s option-chain rows in %s", rows, parts.parent)
            except Exception as exc:
                logger.warning("Could not consolidate %s: %s", parts, exc)
        return merged

    async def record_once(self, now_ist: datetime | None = None) -> dict[str, int]:
        ts = now_ist or datetime.now(tz=IST)
        rec = self._recorder_for(ts)
        universe = await self.provider.get_fno_universe()
        if self.symbols is not None:
            universe = [u for u in universe if u.symbol.upper() in self.symbols]
            # indices outside the NSE instrument universe (SENSEX on BSE) are still recorded
            listed = {u.symbol.upper() for u in universe}
            universe += [
                UnderlyingUniverseItem(
                    symbol=s,
                    exchange="BSE" if s == "SENSEX" else "NSE",
                    is_index=True,
                    sector="INDEX",
                    has_weekly_expiry=s == "SENSEX",
                )
                for s in sorted(self.symbols - listed)
                if s in INDEX_SYMBOLS
            ]
        rec.record_universe(universe)

        candles_saved = 0
        chains_saved = 0
        errors = 0
        for item in universe:
            for tf in ("1d", "1h", "15m", "5m"):
                try:
                    df = await self.provider.get_candles(item.symbol, tf, limit=200, as_of=ts)
                    if not df.empty:
                        rec.record_candles(item.symbol, tf, df)
                        candles_saved += len(df)
                except Exception as exc:
                    errors += 1
                    logger.warning("Failed fetching %s %s candles: %s", item.symbol, tf, exc)
            try:
                expiries = await self.provider.get_available_expiries(item.symbol, as_of=ts)
            except Exception as exc:
                errors += 1
                logger.warning("Failed fetching expiries for %s: %s", item.symbol, exc)
                expiries = []
            for exp in expiries[:2]:
                try:
                    snap = await self.provider.get_option_chain(item.symbol, exp, as_of=ts)
                    if snap is not None and snap.contracts:
                        rec.record_option_chain(snap)
                        chains_saved += 1
                except Exception as exc:
                    errors += 1
                    logger.warning(
                        "Failed fetching %s option chain (%s): %s", item.symbol, exp, exc
                    )
            if self.symbol_delay_seconds > 0:
                await asyncio.sleep(self.symbol_delay_seconds)

        if self.include_breadth:
            try:
                breadth = await self.provider.get_market_breadth(as_of=ts)
                if breadth is not None:
                    rec.record_breadth(breadth)
            except Exception as exc:
                errors += 1
                logger.warning("Failed fetching market breadth: %s", exc)

        rec.flush()
        return {
            "universe": len(universe),
            "candle_rows": candles_saved,
            "option_chains": chains_saved,
            "errors": errors,
        }

    async def run_forever(
        self,
        stop_event: asyncio.Event | None = None,
        market_hours_only: bool = True,
        max_snapshots: int | None = None,
    ) -> dict[str, int]:
        stop = stop_event or asyncio.Event()
        logged_outside_window = False
        last: dict[str, int] = {}
        taken = 0
        while not stop.is_set() and (max_snapshots is None or taken < max_snapshots):
            now_ist = datetime.now(tz=IST)
            if market_hours_only and not is_market_recording_window(now_ist):
                if not logged_outside_window:
                    logger.info(
                        "Outside NSE recording window (sessions 09:10-%s IST); idling.",
                        recording_window_end(now_ist.date()).strftime("%H:%M"),
                    )
                    logged_outside_window = True
                    self.consolidate_recordings()
                try:
                    await asyncio.wait_for(stop.wait(), timeout=60.0)
                except TimeoutError:
                    continue
                break

            logged_outside_window = False
            try:
                last = await self.record_once(now_ist=now_ist)
                logger.info("Recorded snapshot: %s", last)
            except Exception as exc:
                logger.warning(
                    "Recorder cycle failed (waiting for Upstox login?): %s",
                    exc,
                )
            taken += 1
            if max_snapshots is not None and taken >= max_snapshots:
                break
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_seconds)
            except TimeoutError:
                continue
        return last


class LiveTradingDaemon:
    """Market-hours daemon: watchdog, Telegram commands, exit checks, 15-minute decisions."""

    def __init__(
        self,
        orchestrator: TradingEngineOrchestrator,
        config: AppConfig,
        telegram_notifier: TelegramNotifier | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.config = config
        self.telegram = telegram_notifier
        self._last_candle_slot: tuple[date, int, int] | None = None
        self._last_eod_date: date | None = None
        self._telegram_offset: int = 0
        self._startup_reconciled: bool = False
        self._due_decision_time: datetime | None = None
        self._calendar_date: date | None = None

    @staticmethod
    def _is_trading_day(now_ist: datetime) -> bool:
        return nse_calendar().is_session(now_ist.date())

    HOLIDAY_CACHE = "data/market_holidays.json"

    async def _refresh_calendar(self, now_ist: datetime) -> None:
        """Once a day: NSE holidays from Upstox (public endpoint), cached for restarts."""
        if self._calendar_date == now_ist.date():
            return
        self._calendar_date = now_ist.date()
        await asyncio.to_thread(
            refresh_from_upstox, self.config.upstox.base_url, self.HOLIDAY_CACHE
        )

    # seconds after a 15m boundary before deciding: lets the feed finalise the last bar
    SLOT_SETTLE_SECONDS = 20
    # a slot missed by a slow cycle or a restart is still decided (as of its boundary) until
    # the next slot is almost due; 2026-11-30 a 09:35 restart silently skipped the 09:30 slot
    SLOT_MAX_LATE_SECONDS = 840
    # beyond this the cycle runs "late": candles are cut at the slot boundary, so it sees the
    # same bars an on-time decision would have
    SLOT_LATE_AFTER_SECONDS = 60

    def _is_15m_close_slot(self, now_ist: datetime) -> bool:
        if not self._is_trading_day(now_ist):
            return False
        slot_start = now_ist.replace(minute=(now_ist.minute // 15) * 15, second=0, microsecond=0)
        elapsed = (now_ist - slot_start).total_seconds()
        if not (self.SLOT_SETTLE_SECONDS <= elapsed < self.SLOT_MAX_LATE_SECONDS):
            return False
        t = slot_start.timetz().replace(tzinfo=None)
        sh, sm = (int(x) for x in self.config.risk.entry_start_ist.split(":"))
        eh, em = (int(x) for x in self.config.risk.entry_end_ist.split(":"))
        end = time(eh, em)
        # positional (NRML) playbook entries are decided near the close
        wh, wm = (int(x) for x in self.config.risk.swing_entry_end_ist.split(":"))
        end = max(end, time(wh, wm))
        if not (time(sh, sm) <= t <= end):
            return False
        slot = (now_ist.date(), t.hour, t.minute)
        if self._last_candle_slot == slot:
            return False
        self._last_candle_slot = slot
        self._due_decision_time = (
            slot_start + timedelta(seconds=self.SLOT_SETTLE_SECONDS)
            if elapsed > self.SLOT_LATE_AFTER_SECONDS
            else now_ist
        )
        return True

    @staticmethod
    def _in_alert_window(now_ist: datetime) -> bool:
        """Exit alerts only while NSE F&O is open (until 15:30, from 2026-12-07 15:45):
        off-hours prices are stale and positional time exits must fire at the open / 15:00,
        not at midnight or on a weekend."""
        if not nse_calendar().is_session(now_ist.date()):
            return False
        t = now_ist.timetz().replace(tzinfo=None)
        return time(9, 15) <= t <= fo_close_time(now_ist.date())

    async def _poll_telegram_once(self) -> None:
        if self.telegram is None or not self.config.telegram.enabled:
            return
        token = os.getenv(self.config.telegram.bot_token_env, "") or self.telegram.bot_token
        if not token:
            return
        url = f"https://api.telegram.org/bot{token}/getUpdates"
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(url, params={"offset": self._telegram_offset, "timeout": 1})
                resp.raise_for_status()
                updates = resp.json().get("result", [])
        except Exception:
            return

        handlers = {
            "status": lambda: json.dumps(
                {
                    "mode": "advisory",
                    "paused": self.orchestrator.paused_entries,
                    "tracked_open": len(self.orchestrator.advisory_tracker.get_open_tracked()),
                    "reserved_advisories": [
                        {"id": a.advisory_id, "underlying": a.underlying, "status": a.status}
                        for a in self.orchestrator.advisory_tracker.get_open_tracked()
                    ],
                    "pending_alerts": len(self.orchestrator.advisory_tracker.pending_alerts()),
                }
            ),
            "pause": self._pause_entries,
            "resume": self._resume_entries,
            "took": self.orchestrator.advisory_tracker.mark_user_took,
            "closed": self.orchestrator.confirm_advisory_close,
        }
        for upd in updates:
            self._telegram_offset = max(self._telegram_offset, int(upd["update_id"]) + 1)
            msg = upd.get("message") or {}
            sent_at = float(msg.get("date") or 0) if msg else 0.0
            if sent_at and datetime.now(tz=IST).timestamp() - sent_at > 600:
                # queued while the daemon was down: never replay stale /pause etc., but say
                # so, or a /closed would be lost silently and its risk stay reserved
                if msg and "text" in msg and self.telegram.is_authorized(msg["chat"]["id"]):
                    await self.telegram.send_plain(
                        f"Ignored a command sent while the daemon was down: "
                        f"{msg['text'][:60]!r}. Send it again if it still applies."
                    )
                continue
            if msg and "text" in msg:
                chat_id = msg["chat"]["id"]
                reply = await self.telegram.handle_incoming(chat_id, msg["text"], handlers)
                if reply == "UNAUTHORIZED":
                    logger.warning("Ignored Telegram command from unauthorised chat %s", chat_id)
                else:
                    await self.telegram.send_plain(reply)

    def _pause_entries(self) -> str:
        self.orchestrator.paused_entries = True
        return "Advisory cycles paused"

    def _resume_entries(self) -> str:
        self.orchestrator.paused_entries = False
        return "Advisory cycles resumed"

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        stop = stop_event or asyncio.Event()
        load_cache(self.HOLIDAY_CACHE)
        try:
            # False = feed ping failed: leave it for the deferred retry below
            self._startup_reconciled = await self.orchestrator.startup_check(datetime.now(tz=IST))
        except Exception as exc:
            logger.warning(
                "Initial startup check failed (Upstox feed not ready yet?); "
                "keeping advisory daemon online: %s",
                exc,
            )

        tick = 0

        while not stop.is_set():
            now_ist = datetime.now(tz=IST)
            try:
                await self._refresh_calendar(now_ist)
            except Exception as exc:
                logger.warning("Holiday calendar refresh failed: %s", exc)
            if not self._startup_reconciled and tick % 12 == 0:
                try:
                    if await self.orchestrator.provider.ping() and (
                        await self.orchestrator.startup_check(now_ist)
                    ):
                        self._startup_reconciled = True
                        logger.info("Deferred startup feed check succeeded.")
                except Exception as exc:
                    logger.warning("Deferred startup check retry failed: %s", exc)

            if tick % 2 == 0:
                try:
                    await self.orchestrator.check_watchdog(now_ist)
                except Exception as exc:
                    logger.warning("Watchdog check failed: %s", exc)
                try:
                    await self._poll_telegram_once()
                except Exception as exc:
                    logger.warning("Telegram poll failed: %s", exc)

            if tick % 6 == 0 and self._in_alert_window(now_ist):
                try:
                    await self.orchestrator.check_advisory_alerts(now_ist)
                except Exception as exc:
                    logger.warning("Advisory alert check failed: %s", exc)

            self._due_decision_time = None
            should_run_cycle = self._is_15m_close_slot(now_ist)
            decide_at = self._due_decision_time or now_ist
            if decide_at != now_ist:
                logger.warning(
                    "Decision slot %s is %ds late (restart or slow cycle); deciding on its bars",
                    decide_at.strftime("%H:%M"),
                    int((now_ist - decide_at).total_seconds()),
                )
            if should_run_cycle:
                try:
                    t0 = _time.monotonic()
                    res = await self.orchestrator.run_decision_cycle(now_ist=decide_at)
                    logger.info(
                        "Decision cycle %s (%.0fs): %d advisory(ies) sent%s",
                        decide_at.strftime("%H:%M"),
                        _time.monotonic() - t0,
                        len(getattr(res, "advisories", []) or []),
                        ("; " + " | ".join(res.notes)) if getattr(res, "notes", None) else "",
                    )
                except Exception as exc:
                    logger.warning("Decision cycle failed: %s", exc)

            tick += 1
            try:
                await asyncio.wait_for(stop.wait(), timeout=5.0)
            except TimeoutError:
                continue
