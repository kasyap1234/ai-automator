"""Tests for zero-lookahead pivots, MTF structure, VWAP/ATR, Max Pain, and OI walls."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from ai_automator.config import ScannerConfig
from ai_automator.data.provider import IST
from ai_automator.models import (
    OIBuildup,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    TrendState,
)
from ai_automator.scanner.derivatives import analyze_derivatives, compute_max_pain
from ai_automator.scanner.structure import analyze_mtf_structure, detect_swing_pivots


def _make_ohlcv(prices: list[float], start: datetime, step_min: int = 15) -> pd.DataFrame:
    rows = []
    for idx, p in enumerate(prices):
        ts = start + timedelta(minutes=idx * step_min)
        rows.append(
            {
                "timestamp": ts,
                "open": p - 1.0,
                "high": p + 2.0,
                "low": p - 2.0,
                "close": p,
                "volume": 10_000 + idx * 100,
                "oi": 0,
            }
        )
    df = pd.DataFrame(rows).set_index("timestamp")
    return df


def test_zero_lookahead_swing_pivots() -> None:
    start = datetime(2026, 11, 26, 9, 15, tzinfo=IST)
    # Peak at index 3 (price=120), confirmed only when index 6 exists (left=3, right=3)
    base_prices = [100.0, 105.0, 110.0, 120.0, 112.0, 108.0]
    df_short = _make_ohlcv(base_prices, start)
    sh_short, _ = detect_swing_pivots(df_short, left=3, right=3)
    assert sh_short == []

    # Append 7th bar (index 6) -> index 3 is now confirmed
    df_confirmed = _make_ohlcv([*base_prices, 104.0], start)
    sh_conf, _ = detect_swing_pivots(df_confirmed, left=3, right=3)
    assert sh_conf == [(3, 122.0)]

    # Appending future bars must never alter the earlier confirmed pivot
    df_future = _make_ohlcv([*base_prices, 104.0, 130.0, 135.0, 140.0], start)
    sh_future, _ = detect_swing_pivots(df_future, left=3, right=3)
    assert sh_future[0] == (3, 122.0)


def test_mtf_structure_uptrend_bos_vwap_and_orb() -> None:
    prev_day = datetime(2026, 11, 25, 9, 15, tzinfo=IST)
    today = datetime(2026, 11, 26, 9, 15, tzinfo=IST)

    # Prior day + today 15m series forming HH/HL then breaking above last swing high
    prices_today = [
        100.0, 104.0, 108.0, 115.0, 111.0, 107.0, 110.0,  # SH1=117, SL1=105
        114.0, 120.0, 126.0, 121.0, 116.0, 119.0, 123.0,  # SH2=128, SL2=114
        129.5,  # BOS above 128
    ]
    df_prev_15m = _make_ohlcv([95.0, 98.0, 101.0, 99.0, 102.0], prev_day)
    df_today_15m = _make_ohlcv(prices_today, today)
    df_15m = pd.concat([df_prev_15m, df_today_15m])

    df_5m = _make_ohlcv(
        [100.0 + i * 0.8 for i in range(40)],
        today,
        step_min=5,
    )
    df_1d = _make_ohlcv(
        [90.0, 94.0, 96.0, 99.0, 100.0, 95.0],
        datetime(2026, 11, 20, 9, 15, tzinfo=IST),
        step_min=1440,
    )
    # Set prior day (2026-11-25) daily high=104, low=93, close=102 to match df_prev_15m
    df_1d.iloc[-1, df_1d.columns.get_loc("high")] = 104.0
    df_1d.iloc[-1, df_1d.columns.get_loc("low")] = 93.0
    df_1d.iloc[-1, df_1d.columns.get_loc("close")] = 102.0

    summary = analyze_mtf_structure(
        {"1d": df_1d, "15m": df_15m, "5m": df_5m},
        ScannerConfig(),
    )
    assert summary.mtf["15m"].trend == TrendState.UPTREND
    assert summary.mtf["15m"].bos_bull is True
    assert "BOS_BULL_15m" in summary.triggers
    assert "ORB_BREAKOUT_UP" in summary.triggers
    assert summary.pdh == pytest.approx(104.0)
    assert summary.pdl == pytest.approx(93.0)
    assert summary.orb_high == pytest.approx(102.0)
    assert summary.vwap is not None and summary.vwap > 100.0
    assert summary.atr_15m is not None and summary.atr_15m > 0.0
    assert summary.score > 50.0


def test_max_pain_oi_walls_and_buildup() -> None:
    exp = date(2026, 12, 3)
    contracts = [
        # Strike 23900: heavy PE OI (put wall)
        OptionContract(
            symbol="N_23900_CE",
            underlying="NIFTY",
            expiry=exp,
            strike=23900,
            option_type=OptionType.CE,
            ltp=180,
            bid=179,
            ask=181,
            oi=20_000,
            oi_change=1_000,
            volume=10_000,
        ),
        OptionContract(
            symbol="N_23900_PE",
            underlying="NIFTY",
            expiry=exp,
            strike=23900,
            option_type=OptionType.PE,
            ltp=50,
            bid=49.5,
            ask=50.5,
            oi=300_000,
            oi_change=50_000,
            volume=20_000,
        ),
        # Strike 24000: balanced high OI -> Max Pain should land at 24000
        OptionContract(
            symbol="N_24000_CE",
            underlying="NIFTY",
            expiry=exp,
            strike=24000,
            option_type=OptionType.CE,
            ltp=110,
            bid=109.5,
            ask=110.5,
            oi=250_000,
            oi_change=100_000,
            volume=40_000,
        ),
        OptionContract(
            symbol="N_24000_PE",
            underlying="NIFTY",
            expiry=exp,
            strike=24000,
            option_type=OptionType.PE,
            ltp=95,
            bid=94.5,
            ask=95.5,
            oi=260_000,
            oi_change=80_000,
            volume=38_000,
        ),
        # Strike 24100: heavy CE OI (call wall)
        OptionContract(
            symbol="N_24100_CE",
            underlying="NIFTY",
            expiry=exp,
            strike=24100,
            option_type=OptionType.CE,
            ltp=55,
            bid=54.5,
            ask=55.5,
            oi=350_000,
            oi_change=120_000,
            volume=25_000,
        ),
        OptionContract(
            symbol="N_24100_PE",
            underlying="NIFTY",
            expiry=exp,
            strike=24100,
            option_type=OptionType.PE,
            ltp=160,
            bid=159,
            ask=161,
            oi=15_000,
            oi_change=-2_000,
            volume=8_000,
        ),
    ]
    chain = OptionChainSnapshot(
        underlying="NIFTY",
        spot_price=24010.0,
        futures_price=24055.0,
        futures_oi=1_000_000,
        futures_oi_change=150_000,
        timestamp=datetime(2026, 11, 26, 10, 30, tzinfo=IST),
        expiry=exp,
        contracts=contracts,
    )
    assert compute_max_pain(chain) == 24000.0

    deriv = analyze_derivatives(chain, intraday_price_change_pct=0.75)
    assert deriv.futures_oi_buildup == OIBuildup.LONG_BUILDUP
    assert deriv.call_oi_wall is not None and deriv.call_oi_wall.strike == 24100.0
    assert deriv.put_oi_wall is not None and deriv.put_oi_wall.strike == 23900.0
    assert deriv.max_pain == 24000.0
    assert deriv.futures_basis == pytest.approx(45.0)
    assert "OI_SPIKE" in deriv.triggers
