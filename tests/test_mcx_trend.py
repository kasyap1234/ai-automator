"""Tests for MCX Mini/Micro trend-following backtest (charges, execution, stops, rolls, margin)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from ai_automator.backtest.mcx_trend import (
    ALL_MONTHS,
    MCXContractSpec,
    MCXCostModel,
    compute_mcx_leg_charges_inr,
    run_mcx_strategy,
)


def _spec(
    symbol: str = "CRUDEOILM",
    multiplier: float = 10.0,
    margin_pct: float = 0.32,
    roll_months: frozenset[int] = ALL_MONTHS,
) -> dict[str, MCXContractSpec]:
    return {
        symbol: MCXContractSpec(
            symbol=symbol,
            yf_ticker="CL=F",
            multiplier=multiplier,
            margin_pct=margin_pct,
            rolls_per_yr=len(roll_months),
            roll_months=roll_months,
            unit_scale=1.0,
            upstox_asset=symbol,
        )
    }


def _make_bars(
    rows: list[tuple[date, float, float, float, float]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": d, "open": o, "high": h, "low": lo, "close": c, "volume": 1000.0}
            for d, o, h, lo, c in rows
        ]
    )


def test_mcx_leg_charges_ctt_stamp_and_gst() -> None:
    cm = MCXCostModel()
    # Turnover = 100_000 (price=5000, qty=20)
    buy_ch = compute_mcx_leg_charges_inr("BUY", price=5000.0, qty=20.0, model=cm)
    sell_ch = compute_mcx_leg_charges_inr("SELL", price=5000.0, qty=20.0, model=cm)

    # BUY: brokerage 20 + exch 2.1 + sebi 0.1 + stamp 2.0 + GST 18%*(20+2.1+0.1)=3.996 = 28.20
    assert buy_ch == pytest.approx(28.20, abs=0.01)
    # SELL: brokerage 20 + CTT 10.0 + exch 2.1 + sebi 0.1 + GST 3.996 = 36.20
    assert sell_ch == pytest.approx(36.20, abs=0.01)
    assert sell_ch - buy_ch == pytest.approx(8.0, abs=0.01)  # 0.01% CTT (10) - 0.002% stamp (2)


def test_zero_lookahead_signal_executes_next_open() -> None:
    # 25 flat days at 5000, then day 25 closes at 5200 (breakout above 20d high=5010),
    # and day 26 opens at 5300. Entry MUST fill at day 26 open (5300 + slip), never day 25 close!
    start = date(2025, 1, 1)
    rows: list[tuple[date, float, float, float, float]] = []
    d = start
    for _i in range(25):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        rows.append((d, 5000.0, 5010.0, 4990.0, 5000.0))
        d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    sig_day = d
    rows.append((sig_day, 5000.0, 5210.0, 5000.0, 5200.0))  # breakout signal at close
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    fill_day = d
    rows.append((fill_day, 5300.0, 5350.0, 5280.0, 5320.0))
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    rows.append((d, 5320.0, 5350.0, 5300.0, 5330.0))

    cm = MCXCostModel(half_spread_bps=5.0, stop_slip_bps=15.0)
    res = run_mcx_strategy(
        {"CRUDEOILM": _make_bars(rows)},
        "DONCHIAN_20_10",
        specs=_spec(roll_months=frozenset()),
        cost_model=cm,
    )
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.entry_date == fill_day
    assert tr.entry_price == pytest.approx(5300.0 * (1.0 + 5.0 / 10_000.0), rel=1e-4)


def test_gap_through_stop_fills_at_open_not_stop() -> None:
    # Build 26 flat days around 5000 (ATR ~ 20), breakout on day 25, enter at day 26 open 5100
    # (initial stop = 5100 - 2.5 * ~22 = ~5045), then day 27 gaps DOWN to open=4800 (< stop).
    # Exit must be GAP_STOP near 4800, NOT ATR_STOP near 5045.
    d = date(2025, 2, 3)
    rows: list[tuple[date, float, float, float, float]] = []
    for _ in range(25):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        rows.append((d, 5000.0, 5010.0, 4990.0, 5000.0))
        d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    rows.append((d, 5000.0, 5110.0, 4995.0, 5100.0))  # breakout
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    rows.append((d, 5100.0, 5120.0, 5090.0, 5110.0))  # enter at 5100
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    gap_day = d
    rows.append((gap_day, 4800.0, 4820.0, 4790.0, 4810.0))  # huge gap down through stop

    cm = MCXCostModel(half_spread_bps=0.0, stop_slip_bps=15.0)
    res = run_mcx_strategy(
        {"CRUDEOILM": _make_bars(rows)},
        "DONCHIAN_20_10",
        specs=_spec(roll_months=frozenset()),
        cost_model=cm,
    )
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.exit_reason == "GAP_STOP"
    assert tr.exit_date == gap_day
    assert tr.exit_price == pytest.approx(4800.0 * (1.0 - 15.0 / 10_000.0), rel=1e-4)


def test_rollover_costs_charged_across_month_boundary() -> None:
    # Enter in Jan 2025 and hold across Feb 2025 roll boundary; verify roll_costs_inr > 0
    rows: list[tuple[date, float, float, float, float]] = []
    d = date(2024, 12, 16)
    for _ in range(25):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        rows.append((d, 5000.0, 5010.0, 4990.0, 5000.0))
        d += timedelta(days=1)
    # Breakout still in Jan
    while d.weekday() >= 5:
        d += timedelta(days=1)
    rows.append((d, 5000.0, 5060.0, 5000.0, 5050.0))
    # Hold through Feb 3 (first trading day of Feb)
    while d <= date(2025, 2, 10):
        d += timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
        rows.append((d, 5060.0, 5080.0, 5050.0, 5070.0))

    res = run_mcx_strategy(
        {"CRUDEOILM": _make_bars(rows)},
        "DONCHIAN_20_10",
        specs=_spec(roll_months=frozenset({2})),
    )
    assert len(res.trades) == 1
    assert res.trades[0].roll_costs_inr > 0.0


def test_margin_cap_45_pct_enforced_and_negative_price_guarded() -> None:
    # Two contracts with very high lot margin (~120k per lot): cap 45% of 400k = 180k
    # allows at most 1 lot total (cannot enter 2nd contract or 2 lots).
    # Also include a <=0 price bar at the end to verify no crash / no new entry.
    d = date(2025, 1, 1)
    rows_a: list[tuple[date, float, float, float, float]] = []
    rows_b: list[tuple[date, float, float, float, float]] = []
    for _ in range(25):
        while d.weekday() >= 5:
            d += timedelta(days=1)
        rows_a.append((d, 100_000.0, 100_100.0, 99_900.0, 100_000.0))
        rows_b.append((d, 100_000.0, 100_100.0, 99_900.0, 100_000.0))
        d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    # Both break out simultaneously
    rows_a.append((d, 100_000.0, 100_500.0, 100_000.0, 100_400.0))
    rows_b.append((d, 100_000.0, 100_500.0, 100_000.0, 100_400.0))
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    rows_a.append((d, 100_500.0, 100_600.0, 100_400.0, 100_500.0))
    rows_b.append((d, 100_500.0, 100_600.0, 100_400.0, 100_500.0))
    # Negative price day on B
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    rows_a.append((d, 100_500.0, 100_600.0, 100_400.0, 100_550.0))
    rows_b.append((d, -50.0, 10.0, -60.0, -20.0))

    specs = {
        **_spec("A", multiplier=1.0, margin_pct=1.2, roll_months=frozenset()),  # 120k/lot
        **_spec("B", multiplier=1.0, margin_pct=1.2, roll_months=frozenset()),  # 120k/lot
    }
    res = run_mcx_strategy(
        {"A": _make_bars(rows_a), "B": _make_bars(rows_b)},
        "DONCHIAN_20_10",
        specs=specs,
        capital_inr=400_000.0,
        margin_cap_pct=0.45,
    )
    # Total margin cap is 180k; 1 lot of A uses ~120.6k, leaving ~59.4k < 120.6k so B is skipped
    assert res.skipped_margin >= 1
    assert len(res.trades) == 1
    assert res.trades[0].symbol == "A"
