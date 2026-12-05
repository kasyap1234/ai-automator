"""Live market-hours daemon, live OpenAlgo session recorder, and offline smoke generator."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time as _time
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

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
    MarketBreadth,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    Timeframe,
    UnderlyingUniverseItem,
)
from ai_automator.runtime.orchestrator import INDEX_SYMBOLS, TradingEngineOrchestrator

logger = logging.getLogger(__name__)


def _build_smoke_candles(
    start: datetime,
    base: float,
    step: float,
    count: int,
    step_min: int,
) -> pd.DataFrame:
    rows = []
    for i in range(count):
        close = base + i * step
        rows.append(
            {
                "timestamp": start + timedelta(minutes=i * step_min),
                "open": close - 0.5,
                "high": close + 1.8,
                "low": close - 1.8,
                "close": close,
                "volume": 25_000 + (i * 400 if i < count - 1 else 80_000),
                "oi": 0,
            }
        )
    return pd.DataFrame(rows).set_index("timestamp")


def _build_smoke_chain(
    underlying: str,
    spot: float,
    ts: datetime,
    expiry: date,
    spread_pct: float,
    lot_size: int,
) -> OptionChainSnapshot:
    step = 50.0 if spot > 10000 else 20.0
    atm = round(spot / step) * step
    contracts = []
    for offset in range(-5, 6):
        strike = atm + offset * step
        for opt in (OptionType.CE, OptionType.PE):
            mid = max(25.0, 150.0 - abs(offset) * 14.0)
            half = mid * (spread_pct / 200.0)
            delta = 0.50 if offset == 0 else max(0.20, 0.50 - abs(offset) * 0.06)
            if opt == OptionType.PE:
                delta = -delta
            contracts.append(
                OptionContract(
                    symbol=f"{underlying}_{int(strike)}_{opt.value}",
                    underlying=underlying,
                    expiry=expiry,
                    strike=strike,
                    option_type=opt,
                    ltp=round(mid, 2),
                    bid=round(mid - half, 2),
                    ask=round(mid + half, 2),
                    oi=220_000,
                    oi_change=30_000,
                    volume=20_000,
                    iv=14.0,
                    delta=delta,
                    lot_size=lot_size,
                )
            )
    return OptionChainSnapshot(
        underlying=underlying,
        spot_price=spot,
        futures_price=spot + 15.0,
        futures_oi=1_000_000,
        futures_oi_change=90_000,
        timestamp=ts,
        expiry=expiry,
        contracts=contracts,
    )


def build_sample_smoke_recording(target_dir: Path | str) -> tuple[Path, datetime]:
    """Generate a self-contained multi-symbol F&O Parquet session for offline smoke testing."""
    session_dir = Path(target_dir)
    rec = SessionRecorder(session_dir)
    universe = [
        UnderlyingUniverseItem(
            symbol="NIFTY", is_index=True, sector="INDEX", lot_size=25, has_weekly_expiry=True
        ),
        UnderlyingUniverseItem(symbol="RELIANCE", is_index=False, sector="ENERGY", lot_size=250),
        UnderlyingUniverseItem(symbol="HDFCBANK", is_index=False, sector="BANKING", lot_size=550),
        UnderlyingUniverseItem(symbol="TCS", is_index=False, sector="IT", lot_size=175),
        UnderlyingUniverseItem(
            symbol="ILLIQUID_MID", is_index=False, sector="CHEMICALS", lot_size=500
        ),
    ]
    rec.record_universe(universe)

    prev_15m = datetime(2026, 11, 25, 9, 15, tzinfo=IST)
    today_15m = datetime(2026, 11, 26, 9, 15, tzinfo=IST)
    as_of = today_15m + timedelta(minutes=15 * 14)  # 12:45 IST

    specs = (
        ("NIFTY", 23900.0, 6.0, 25, 0.4, date(2026, 12, 3)),
        ("RELIANCE", 2900.0, 2.2, 250, 0.5, date(2026, 12, 31)),
        ("HDFCBANK", 1720.0, 1.8, 550, 0.45, date(2026, 12, 31)),
        ("TCS", 4120.0, 0.2, 175, 0.5, date(2026, 12, 31)),
        ("ILLIQUID_MID", 1200.0, -1.2, 500, 3.8, date(2026, 12, 31)),
    )
    for sym, base, step, lot, spread, exp in specs:
        prev_start = base - 25 * step if step > 0 else base + 25 * abs(step)
        c15_prev = _build_smoke_candles(prev_15m, prev_start, step * 0.3, 10, 15)
        c15_today = _build_smoke_candles(today_15m, base, step, 15, 15)
        c15 = pd.concat([c15_prev, c15_today])
        c5 = _build_smoke_candles(today_15m, base, step / 3.0, 43, 5)
        c1d = _build_smoke_candles(
            datetime(2026, 11, 19, 9, 15, tzinfo=IST),
            base - 35 if step >= 0 else base + 35,
            3.5 if step >= 0 else -2.5,
            7,
            1440,
        )
        rec.record_candles(sym, Timeframe.M15, c15)
        rec.record_candles(sym, Timeframe.M5, c5)
        rec.record_candles(sym, Timeframe.D1, c1d)

        spot = float(c15_today["close"].iloc[-1])
        rec.record_option_chain(_build_smoke_chain(sym, spot, as_of, exp, spread, lot))

    rec.record_breadth(MarketBreadth(timestamp=as_of, india_vix=13.4))
    rec.flush()
    return session_dir, as_of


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
    """Periodically captures live OpenAlgo F&O data into Parquet for Replay Mode."""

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
                    logger.warning(
                        "Failed fetching %s %s candles: %s", item.symbol, tf, exc
                    )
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
                    "Recorder cycle failed (waiting for OpenAlgo/Upstox login?): %s",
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
    """Continuous market-hours daemon coordinating Watchdog, Stops, AI, Telegram & EOD."""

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
        self._last_early_trigger_slot: tuple[date, int, int] | None = None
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
        if self.config.runtime.decision_engine == "rules":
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
                resp = await client.get(
                    url, params={"offset": self._telegram_offset, "timeout": 1}
                )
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
                continue  # queued while the daemon was down: never replay stale /pause etc.
            if msg and "text" in msg:
                chat_id = msg["chat"]["id"]
                reply = await self.telegram.handle_incoming(chat_id, msg["text"], handlers)
                if reply == "UNAUTHORIZED":
                    logger.warning("Ignored Telegram command from unauthorised chat %s", chat_id)
                else:
                    await self.telegram.send_plain(reply)

    def _in_entry_window(self, now_ist: datetime) -> bool:
        if not self._is_trading_day(now_ist):
            return False
        t = now_ist.timetz().replace(tzinfo=None)
        sh, sm = (int(x) for x in self.config.risk.entry_start_ist.split(":"))
        eh, em = (int(x) for x in self.config.risk.entry_end_ist.split(":"))
        return time(sh, sm) <= t <= time(eh, em)

    async def _check_early_event_wakeup(self, now_ist: datetime) -> bool:
        """Fast 60s check for NIFTY/BANKNIFTY ORB/PDH/PDL break or RVOL spike between 15m bars.

        AI engine only: the rules playbook was backtested on 15-minute decision closes, so
        off-schedule decisions would be untested entries."""
        if self.config.runtime.decision_engine == "rules":
            return False
        if not self.config.runtime.enable_event_wakeups or not self._in_entry_window(now_ist):
            return False
        t = now_ist.timetz().replace(tzinfo=None)
        if t.minute % 15 == 0:
            return False
        bucket = (now_ist.date(), t.hour, (t.minute // 15) * 15)
        if self._last_early_trigger_slot == bucket:
            return False

        from ai_automator.scanner.structure import analyze_mtf_structure

        for sym in ("NIFTY", "BANKNIFTY"):
            try:
                df5 = await self.orchestrator.provider.get_candles(
                    sym, "5m", limit=40, as_of=now_ist
                )
                df15 = await self.orchestrator.provider.get_candles(
                    sym, "15m", limit=30, as_of=now_ist
                )
                df1d = await self.orchestrator.provider.get_candles(
                    sym, "1d", limit=5, as_of=now_ist
                )
            except Exception:
                continue
            if df5.empty:
                continue
            struct = analyze_mtf_structure(
                {"5m": df5, "15m": df15, "1d": df1d}, self.config.scanner
            )
            hot_triggers = {
                "ORB_BREAKOUT_UP",
                "ORB_BREAKOUT_DOWN",
                "RVOL_SPIKE",
                "BOS_BULL_15m",
                "BOS_BEAR_15m",
            }
            if any(tr in hot_triggers for tr in struct.triggers):
                self._last_early_trigger_slot = bucket
                logger.info(
                    "Early event wakeup triggered by %s (%s)", sym, ", ".join(struct.triggers)
                )
                return True
        return False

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
            await self.orchestrator.startup_check(datetime.now(tz=IST))
            self._startup_reconciled = True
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
                    if await self.orchestrator.provider.ping():
                        await self.orchestrator.startup_check(now_ist)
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
            if not should_run_cycle and tick % 12 == 6:
                try:
                    should_run_cycle = await self._check_early_event_wakeup(now_ist)
                except Exception as exc:
                    logger.warning("Early event wakeup check failed: %s", exc)

            if should_run_cycle:
                try:
                    t0 = _time.monotonic()
                    res = await self.orchestrator.run_decision_cycle(
                        now_ist=decide_at, render_charts=False
                    )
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


def serialize_smoke_output(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, default=str)
