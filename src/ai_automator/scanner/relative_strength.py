"""Pillar 3: Full-universe Market Breadth & Relative Strength calculations."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

import pandas as pd

from ai_automator.models import MarketBreadth, RelativeStrengthSummary, UnderlyingUniverseItem


def compute_intraday_change_pct(
    candles_15m: pd.DataFrame,
    candles_1d: pd.DataFrame | None = None,
) -> float:
    """Compute intraday % change vs previous close (or current day open fallback)."""
    if candles_15m is None or candles_15m.empty:
        if candles_1d is not None and len(candles_1d) >= 2:
            prev_c = float(candles_1d["close"].iloc[-2])
            curr_c = float(candles_1d["close"].iloc[-1])
            return ((curr_c - prev_c) / prev_c) * 100.0 if prev_c > 0 else 0.0
        return 0.0

    last_close = float(candles_15m["close"].iloc[-1])
    current_day = candles_15m.index[-1].date()

    # Prefer prior day close from 1d or intraday
    prev_close: float | None = None
    if candles_1d is not None and not candles_1d.empty:
        prior_1d = candles_1d[candles_1d.index.date < current_day]
        if not prior_1d.empty:
            prev_close = float(prior_1d["close"].iloc[-1])
    if prev_close is None:
        prior_intra = candles_15m[candles_15m.index.date < current_day]
        if not prior_intra.empty:
            prev_close = float(prior_intra["close"].iloc[-1])
    if prev_close is None:
        today_bars = candles_15m[candles_15m.index.date == current_day]
        if not today_bars.empty:
            prev_close = float(today_bars["open"].iloc[0])

    if prev_close is None or prev_close <= 0:
        return 0.0
    return ((last_close - prev_close) / prev_close) * 100.0


def compute_market_breadth(
    universe: list[UnderlyingUniverseItem],
    changes_by_symbol: dict[str, float],
    timestamp: datetime,
    base_breadth: MarketBreadth | None = None,
) -> MarketBreadth:
    """Aggregate Advances/Declines and Sector RS across the entire scanned F&O universe."""
    advances = 0
    declines = 0
    unchanged = 0
    sector_changes: dict[str, list[float]] = defaultdict(list)

    for item in universe:
        chg = changes_by_symbol.get(item.symbol)
        if chg is None:
            continue
        if not item.is_index:
            if chg > 0.05:
                advances += 1
            elif chg < -0.05:
                declines += 1
            else:
                unchanged += 1
            sector_changes[item.sector].append(chg)

    ad_ratio = round(advances / max(1, declines), 3) if (advances + declines) > 0 else 1.0
    sector_rs = {
        sector: round(sum(vals) / len(vals), 3)
        for sector, vals in sector_changes.items()
        if vals
    }

    nifty_chg = changes_by_symbol.get("NIFTY")
    if nifty_chg is None and base_breadth is not None:
        nifty_chg = base_breadth.nifty_change_pct
    return MarketBreadth(
        timestamp=timestamp,
        advances=advances,
        declines=declines,
        unchanged=unchanged,
        ad_ratio=ad_ratio,
        india_vix=base_breadth.india_vix if base_breadth else None,
        nifty_change_pct=round(nifty_chg or 0.0, 3),
        sector_rs=sector_rs,
    )


def analyze_relative_strength(
    item: UnderlyingUniverseItem,
    intraday_change_pct: float,
    breadth: MarketBreadth,
    candles_1d: pd.DataFrame | None = None,
    nifty_1d: pd.DataFrame | None = None,
) -> RelativeStrengthSummary:
    """Compute RS vs Nifty, RS vs Sector, optional 5-day RS, and 0..100 score."""
    rs_vs_nifty = round(intraday_change_pct - breadth.nifty_change_pct, 3)
    sector_chg = breadth.sector_rs.get(item.sector, breadth.nifty_change_pct)
    rs_vs_sector = round(intraday_change_pct - sector_chg, 3)

    multiday_5d: float | None = None
    if (
        candles_1d is not None
        and nifty_1d is not None
        and len(candles_1d) >= 6
        and len(nifty_1d) >= 6
    ):
        s_close_now = float(candles_1d["close"].iloc[-1])
        s_close_prev = float(candles_1d["close"].iloc[-6])
        n_close_now = float(nifty_1d["close"].iloc[-1])
        n_close_prev = float(nifty_1d["close"].iloc[-6])
        s_ret = (s_close_now / s_close_prev - 1.0) * 100.0
        n_ret = (n_close_now / n_close_prev - 1.0) * 100.0
        multiday_5d = round(s_ret - n_ret, 3)

    # Score rewards clear outperformance or underperformance (leaders & laggards)
    mag = abs(rs_vs_nifty) * 12.0 + abs(rs_vs_sector) * 8.0
    if multiday_5d is not None:
        mag += min(15.0, abs(multiday_5d) * 2.0)
    score = max(10.0, min(100.0, round(35.0 + mag, 2)))

    return RelativeStrengthSummary(
        intraday_change_pct=round(intraday_change_pct, 3),
        rs_vs_nifty=rs_vs_nifty,
        rs_vs_sector=rs_vs_sector,
        multiday_rs_5d=multiday_5d,
        score=score,
    )
