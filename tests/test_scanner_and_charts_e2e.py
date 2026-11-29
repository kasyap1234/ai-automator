"""End-to-end Milestone 1 test: Recorded Parquet -> Scanner -> Liquidity Gate -> MTF PNG Charts."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from ai_automator.charts.renderer import MTFChartRenderer
from ai_automator.config import AppConfig
from ai_automator.data.events import EventCalendar
from ai_automator.data.provider import IST
from ai_automator.data.recorder import SessionRecorder
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.models import (
    EventItem,
    EventSeverity,
    MarketBreadth,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    Timeframe,
    UnderlyingUniverseItem,
)
from ai_automator.scanner.engine import FnOScannerEngine


def _build_series(
    start: datetime,
    base: float,
    step: float,
    count: int,
    step_min: int,
) -> pd.DataFrame:
    rows = []
    for i in range(count):
        c = base + i * step
        rows.append(
            {
                "timestamp": start + timedelta(minutes=i * step_min),
                "open": c - 0.5,
                "high": c + 1.8,
                "low": c - 1.8,
                "close": c,
                "volume": 20_000 + (i * 500 if i < count - 1 else 80_000),
                "oi": 0,
            }
        )
    return pd.DataFrame(rows).set_index("timestamp")


def _build_snapshot(
    underlying: str,
    spot: float,
    ts: datetime,
    expiry: date,
    spread_pct: float,
    oi: int,
) -> OptionChainSnapshot:
    step = 50.0 if spot > 10000 else 20.0
    atm = round(spot / step) * step
    contracts = []
    for offset in range(-5, 6):
        strike = atm + offset * step
        for opt in (OptionType.CE, OptionType.PE):
            mid = max(25.0, 140.0 - abs(offset) * 14.0)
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
                    oi=oi + (50_000 if offset in (-2, 2) else 0),
                    oi_change=oi // 4 if offset == 0 else oi // 10,
                    volume=5_000,
                    iv=14.2 if opt == OptionType.CE else 15.0,
                    delta=delta,
                    lot_size=25,
                )
            )
    return OptionChainSnapshot(
        underlying=underlying,
        spot_price=spot,
        futures_price=spot + 12.0,
        futures_oi=900_000,
        futures_oi_change=120_000,
        timestamp=ts,
        expiry=expiry,
        contracts=contracts,
    )


@pytest.mark.asyncio
async def test_e2e_scanner_and_chart_rendering(tmp_path: Path) -> None:
    session_dir = tmp_path / "session"
    rec = SessionRecorder(session_dir)

    universe = [
        UnderlyingUniverseItem(
            symbol="NIFTY",
            is_index=True,
            sector="INDEX",
            lot_size=25,
            has_weekly_expiry=True,
        ),
        UnderlyingUniverseItem(
            symbol="RELIANCE", is_index=False, sector="ENERGY", lot_size=250
        ),
        UnderlyingUniverseItem(
            symbol="ILLIQUID_MID", is_index=False, sector="CHEMICALS", lot_size=500
        ),
    ]
    rec.record_universe(universe)

    prev_15m = datetime(2026, 11, 25, 9, 15, tzinfo=IST)
    today_15m = datetime(2026, 11, 26, 9, 15, tzinfo=IST)
    as_of = today_15m + timedelta(minutes=15 * 14)

    sym_specs = (("NIFTY", 23900.0, 6.0), ("RELIANCE", 2900.0, 2.2), ("ILLIQUID_MID", 1200.0, -1.0))
    for sym, base, step in sym_specs:
        prev_start = base - 25 * step if step > 0 else base + 25 * abs(step)
        c15_prev = _build_series(prev_15m, prev_start, step * 0.3, 10, 15)
        c15_today = _build_series(today_15m, base, step, 15, 15)
        c15 = pd.concat([c15_prev, c15_today])
        c5 = _build_series(today_15m, base, step / 3.0, 43, 5)
        d1_start = base - 40 if step > 0 else base + 40
        d1_step = 4.0 if step > 0 else -3.0
        c1d = _build_series(datetime(2026, 11, 19, 9, 15, tzinfo=IST), d1_start, d1_step, 7, 1440)
        rec.record_candles(sym, Timeframe.M15, c15)
        rec.record_candles(sym, Timeframe.M5, c5)
        rec.record_candles(sym, Timeframe.D1, c1d)

    # NIFTY has 0DTE (Nov 26) + next weekly (Dec 3) -> engine must roll to Dec 3
    rec.record_option_chain(
        _build_snapshot("NIFTY", 23984.0, as_of, date(2026, 11, 26), 0.4, 200_000)
    )
    rec.record_option_chain(
        _build_snapshot("NIFTY", 23984.0, as_of, date(2026, 12, 3), 0.4, 200_000)
    )
    rec.record_option_chain(
        _build_snapshot("RELIANCE", 2930.8, as_of, date(2026, 12, 31), 0.5, 150_000)
    )
    # Illiquid stock fails spread limit (3.8% > 1.5%)
    rec.record_option_chain(
        _build_snapshot("ILLIQUID_MID", 1186.0, as_of, date(2026, 12, 31), 3.8, 120_000)
    )

    rec.record_breadth(MarketBreadth(timestamp=as_of, india_vix=13.5))
    rec.flush()

    cfg = AppConfig()
    cfg.charts.output_dir = str(tmp_path / "charts")
    calendar = EventCalendar(
        [
            EventItem(
                date=date(2026, 11, 27),
                time_ist="10:00",
                title="GDP Data Release",
                scope="MACRO",
                severity=EventSeverity.HIGH,
            )
        ]
    )
    provider = ParquetReplayProvider(session_dir, clock=ReplayClock(as_of))
    renderer = MTFChartRenderer(cfg.charts)
    engine = FnOScannerEngine(
        provider=provider, config=cfg, calendar=calendar, chart_renderer=renderer
    )

    report = await engine.run_scan(as_of=as_of, render_charts=True)

    # Illiquid stock still contributes to full-universe breadth (RELIANCE vs ILLIQUID_MID)
    assert report.universe_scanned == 3
    assert report.breadth.advances == 1
    assert report.breadth.declines == 1
    assert "ILLIQUID_MID" in report.rejected_liquidity

    assert report.liquidity_passed == 2
    symbols = {b.universe_item.symbol: b for b in report.shortlisted}
    assert set(symbols.keys()) == {"NIFTY", "RELIANCE"}

    # NIFTY rolled off 0DTE Nov 26 onto Dec 3
    assert symbols["NIFTY"].selected_expiry == date(2026, 12, 3)
    assert symbols["NIFTY"].dte == 7

    # Events attached & real PNG charts rendered
    for brief in report.shortlisted:
        assert len(brief.upcoming_events) == 1
        chart_file = Path(brief.chart_paths["mtf"])
        assert chart_file.exists()
        with Image.open(chart_file) as img:
            width, height = img.size
            assert width > 500 and height > 300
