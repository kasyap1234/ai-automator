"""Synthetic multi-symbol Parquet recording, used as sample data by the recorder tests."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ai_automator.data.provider import IST
from ai_automator.data.recorder import SessionRecorder
from ai_automator.models import (
    MarketBreadth,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    Timeframe,
    UnderlyingUniverseItem,
)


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
