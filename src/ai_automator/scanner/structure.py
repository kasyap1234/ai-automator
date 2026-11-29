"""Pillar 1: Zero-lookahead multi-timeframe price structure & intraday levels."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_automator.config import ScannerConfig
from ai_automator.models import (
    StructureLevel,
    StructureSummary,
    TimeframeStructure,
    TrendState,
)


def _safe_float(val: float | int | np.floating | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def detect_swing_pivots(
    df: pd.DataFrame,
    left: int = 3,
    right: int = 3,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Detect fractal swing highs and lows without lookahead bias.

    A pivot at index `i` is confirmed only once bar `i + right` exists in `df`.
    """
    n = len(df)
    if n < left + right + 1:
        return [], []

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        if highs[i] == np.max(win_h) and np.sum(win_h == highs[i]) >= 1:
            # Break ties cleanly: require strictly higher than left bars or rightmost in tie
            if np.all(highs[i - left : i] < highs[i]) and np.all(
                highs[i + 1 : i + right + 1] <= highs[i]
            ):
                swing_highs.append((i, float(highs[i])))
        if lows[i] == np.min(win_l) and np.sum(win_l == lows[i]) >= 1:
            if np.all(lows[i - left : i] > lows[i]) and np.all(
                lows[i + 1 : i + right + 1] >= lows[i]
            ):
                swing_lows.append((i, float(lows[i])))

    return swing_highs, swing_lows


def compute_atr(df: pd.DataFrame, period: int = 14) -> float | None:
    """Compute latest ATR safely even for short dataframes."""
    if len(df) < 2:
        return None
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    win = min(period, len(tr))
    atr_val = tr.rolling(window=win, min_periods=1).mean().iloc[-1]
    return _safe_float(atr_val)


def _classify_timeframe(
    tf: str,
    df: pd.DataFrame,
    left: int,
    right: int,
    atr_period: int,
) -> TimeframeStructure:
    if df.empty:
        return TimeframeStructure(timeframe=tf)

    sh, sl = detect_swing_pivots(df, left=left, right=right)
    last_sh = sh[-1][1] if len(sh) >= 1 else None
    prev_sh = sh[-2][1] if len(sh) >= 2 else None
    last_sl = sl[-1][1] if len(sl) >= 1 else None
    prev_sl = sl[-2][1] if len(sl) >= 2 else None

    trend = TrendState.RANGE
    if last_sh is not None and prev_sh is not None and last_sl is not None and prev_sl is not None:
        hh = last_sh > prev_sh
        hl = last_sl > prev_sl
        lh = last_sh < prev_sh
        ll = last_sl < prev_sl
        if hh and hl:
            trend = TrendState.UPTREND
        elif lh and ll:
            trend = TrendState.DOWNTREND
        elif hh and ll:
            trend = TrendState.CHOPPY
        else:
            trend = TrendState.RANGE
    elif len(df) >= 5:
        first_close = float(df["close"].iloc[0])
        last_close = float(df["close"].iloc[-1])
        pct = (last_close - first_close) / first_close * 100.0 if first_close else 0.0
        if pct > 0.5:
            trend = TrendState.UPTREND
        elif pct < -0.5:
            trend = TrendState.DOWNTREND

    latest_close = float(df["close"].iloc[-1])
    bos_bull = False
    bos_bear = False
    choch_bull = False
    choch_bear = False

    if last_sh is not None and latest_close > last_sh:
        if trend == TrendState.DOWNTREND:
            choch_bull = True
        else:
            bos_bull = True
        trend = TrendState.UPTREND
    if last_sl is not None and latest_close < last_sl:
        if trend == TrendState.UPTREND:
            choch_bear = True
        else:
            bos_bear = True
        trend = TrendState.DOWNTREND

    return TimeframeStructure(
        timeframe=tf,
        trend=trend,
        last_swing_high=_safe_float(last_sh),
        prev_swing_high=_safe_float(prev_sh),
        last_swing_low=_safe_float(last_sl),
        prev_swing_low=_safe_float(prev_sl),
        bos_bull=bos_bull,
        bos_bear=bos_bear,
        choch_bull=choch_bull,
        choch_bear=choch_bear,
        atr=compute_atr(df, period=atr_period),
    )


def _compute_session_vwap(
    df: pd.DataFrame,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    if df.empty or "volume" not in df.columns:
        return None, None, None, None, None
    last_date = df.index[-1].date()
    session = df[df.index.date == last_date]
    if session.empty:
        return None, None, None, None, None
    tp = (
        session["high"].astype(float)
        + session["low"].astype(float)
        + session["close"].astype(float)
    ) / 3.0
    vol = session["volume"].astype(float).clip(lower=0.0)
    cum_vol = float(vol.sum())
    if cum_vol <= 0:
        vwap_val = float(tp.iloc[-1])
        return vwap_val, vwap_val, vwap_val, vwap_val, vwap_val
    vwap_series = (tp * vol).cumsum() / vol.cumsum()
    vwap_val = float(vwap_series.iloc[-1])
    variance = (((tp - vwap_val) ** 2) * vol).sum() / cum_vol
    std = math.sqrt(max(0.0, float(variance)))
    return (
        _safe_float(vwap_val),
        _safe_float(vwap_val + std),
        _safe_float(vwap_val - std),
        _safe_float(vwap_val + 2.0 * std),
        _safe_float(vwap_val - 2.0 * std),
    )


def _extract_prev_day_levels(
    candles_by_tf: dict[str, pd.DataFrame],
) -> tuple[float | None, float | None, float | None]:
    df_1d = candles_by_tf.get("1d")
    if df_1d is not None and len(df_1d) >= 2:
        # Check if last daily bar is today's incomplete/current bar or prior session
        df_intra = candles_by_tf.get("15m")
        if df_intra is None or df_intra.empty:
            df_intra = candles_by_tf.get("5m")
        if df_intra is not None and not df_intra.empty:
            current_day = df_intra.index[-1].date()
            prior = df_1d[df_1d.index.date < current_day]
            if not prior.empty:
                prev_row = prior.iloc[-1]
                return (
                    _safe_float(prev_row["high"]),
                    _safe_float(prev_row["low"]),
                    _safe_float(prev_row["close"]),
                )
        prev_row = df_1d.iloc[-2]
        return (
            _safe_float(prev_row["high"]),
            _safe_float(prev_row["low"]),
            _safe_float(prev_row["close"]),
        )

    df_intra = candles_by_tf.get("15m")
    if df_intra is None or df_intra.empty:
        df_intra = candles_by_tf.get("5m")
    if df_intra is not None and not df_intra.empty:
        current_day = df_intra.index[-1].date()
        prior = df_intra[df_intra.index.date < current_day]
        if not prior.empty:
            prev_day = prior.index[-1].date()
            prev_session = prior[prior.index.date == prev_day]
            return (
                _safe_float(prev_session["high"].max()),
                _safe_float(prev_session["low"].min()),
                _safe_float(prev_session["close"].iloc[-1]),
            )
    return None, None, None


def analyze_mtf_structure(
    candles_by_tf: dict[str, pd.DataFrame],
    config: ScannerConfig,
) -> StructureSummary:
    """Compute Pillar 1 multi-timeframe structure, session levels, triggers, and score."""
    mtf: dict[str, TimeframeStructure] = {}
    for tf in ("1d", "1h", "15m", "5m"):
        df = candles_by_tf.get(tf)
        if df is not None and not df.empty:
            mtf[tf] = _classify_timeframe(
                tf=tf,
                df=df,
                left=config.pivot_left,
                right=config.pivot_right,
                atr_period=config.atr_period,
            )

    exec_df = candles_by_tf.get("5m")
    if exec_df is None or exec_df.empty:
        exec_df = candles_by_tf.get("15m")
    if exec_df is None or exec_df.empty:
        exec_df = next((d for d in candles_by_tf.values() if not d.empty), pd.DataFrame())

    spot_price = float(exec_df["close"].iloc[-1]) if not exec_df.empty else 0.0

    m15_df = candles_by_tf.get("15m", pd.DataFrame())
    m5_df = candles_by_tf.get("5m", pd.DataFrame())

    vwap_src = m5_df if not m5_df.empty else m15_df
    vwap, u1, l1, u2, l2 = _compute_session_vwap(vwap_src)
    pdh, pdl, pdc = _extract_prev_day_levels(candles_by_tf)

    orb_high: float | None = None
    orb_low: float | None = None
    if not m15_df.empty:
        today = m15_df.index[-1].date()
        today_15m = m15_df[m15_df.index.date == today]
        if not today_15m.empty:
            orb_high = _safe_float(today_15m.iloc[0]["high"])
            orb_low = _safe_float(today_15m.iloc[0]["low"])
    elif not m5_df.empty:
        today = m5_df.index[-1].date()
        today_5m = m5_df[m5_df.index.date == today]
        first_15 = today_5m.iloc[:3]
        if not first_15.empty:
            orb_high = _safe_float(first_15["high"].max())
            orb_low = _safe_float(first_15["low"].min())

    atr_15m = mtf["15m"].atr if "15m" in mtf else compute_atr(vwap_src, config.atr_period)

    rvol_15m: float | None = None
    rvol_df = m15_df if not m15_df.empty else vwap_src
    if not rvol_df.empty and len(rvol_df) >= 2:
        hist_vol = rvol_df["volume"].iloc[:-1].tail(config.rvol_period).astype(float)
        mean_vol = float(hist_vol.mean()) if not hist_vol.empty else 0.0
        latest_vol = float(rvol_df["volume"].iloc[-1])
        if mean_vol > 0:
            rvol_15m = _safe_float(latest_vol / mean_vol)

    triggers: list[str] = []
    for tf_name in ("15m", "5m"):
        ts = mtf.get(tf_name)
        if ts is None:
            continue
        if ts.bos_bull:
            triggers.append(f"BOS_BULL_{tf_name}")
        if ts.bos_bear:
            triggers.append(f"BOS_BEAR_{tf_name}")
        if ts.choch_bull:
            triggers.append(f"CHOCH_BULL_{tf_name}")
        if ts.choch_bear:
            triggers.append(f"CHOCH_BEAR_{tf_name}")

    if spot_price > 0 and orb_high is not None and spot_price > orb_high:
        triggers.append("ORB_BREAKOUT_UP")
    if spot_price > 0 and orb_low is not None and spot_price < orb_low:
        triggers.append("ORB_BREAKOUT_DOWN")
    if spot_price > 0 and pdh is not None and spot_price > pdh:
        triggers.append("PDH_BREAK")
    if spot_price > 0 and pdl is not None and spot_price < pdl:
        triggers.append("PDL_BREAK")
    if rvol_15m is not None and rvol_15m >= config.rvol_spike_threshold:
        triggers.append("RVOL_SPIKE")
    if (
        spot_price > 0
        and vwap is not None
        and not vwap_src.empty
        and len(vwap_src) >= 2
        and float(vwap_src["close"].iloc[-2]) < vwap < spot_price
    ):
        triggers.append("VWAP_RECLAIM")

    # MTF alignment & score (0..100)
    trends = [ts.trend for ts in mtf.values()]
    bull_count = sum(1 for t in trends if t == TrendState.UPTREND)
    bear_count = sum(1 for t in trends if t == TrendState.DOWNTREND)
    choppy_count = sum(1 for t in trends if t == TrendState.CHOPPY)

    if bull_count >= 3 and bear_count == 0:
        alignment = "STRONG_BULLISH"
    elif bear_count >= 3 and bull_count == 0:
        alignment = "STRONG_BEARISH"
    elif bull_count > bear_count and bull_count >= 2:
        alignment = "BULLISH"
    elif bear_count > bull_count and bear_count >= 2:
        alignment = "BEARISH"
    elif choppy_count >= 2:
        alignment = "CHOPPY"
    else:
        alignment = "MIXED"

    score = 35.0
    score += max(bull_count, bear_count) * 10.0
    if alignment in {"STRONG_BULLISH", "STRONG_BEARISH"}:
        score += 12.0
    if any(t.startswith(("BOS_", "CHOCH_")) for t in triggers):
        score += 12.0
    breakout_triggers = {"ORB_BREAKOUT_UP", "ORB_BREAKOUT_DOWN", "PDH_BREAK", "PDL_BREAK"}
    if any(t in breakout_triggers for t in triggers):
        score += 10.0
    if "RVOL_SPIKE" in triggers:
        score += 8.0
    if alignment == "CHOPPY":
        score -= 18.0
    score = max(0.0, min(100.0, round(score, 2)))

    key_levels: list[StructureLevel] = []
    if pdh is not None:
        key_levels.append(StructureLevel(price=pdh, kind="PDH", timeframe="1d"))
    if pdl is not None:
        key_levels.append(StructureLevel(price=pdl, kind="PDL", timeframe="1d"))
    if orb_high is not None:
        key_levels.append(StructureLevel(price=orb_high, kind="ORB_HIGH", timeframe="15m"))
    if orb_low is not None:
        key_levels.append(StructureLevel(price=orb_low, kind="ORB_LOW", timeframe="15m"))
    if vwap is not None:
        key_levels.append(StructureLevel(price=vwap, kind="VWAP", timeframe="5m"))
    for tf_name, ts in mtf.items():
        if ts.last_swing_high is not None:
            kind_h = (
                "RESISTANCE"
                if (spot_price <= 0 or ts.last_swing_high >= spot_price)
                else "SUPPORT"
            )
            key_levels.append(
                StructureLevel(price=ts.last_swing_high, kind=kind_h, timeframe=tf_name)
            )
        if ts.last_swing_low is not None:
            kind_l = (
                "SUPPORT"
                if (spot_price <= 0 or ts.last_swing_low <= spot_price)
                else "RESISTANCE"
            )
            key_levels.append(
                StructureLevel(price=ts.last_swing_low, kind=kind_l, timeframe=tf_name)
            )

    return StructureSummary(
        spot_price=round(spot_price, 2),
        mtf=mtf,
        mtf_alignment=alignment,
        pdh=pdh,
        pdl=pdl,
        pdc=pdc,
        orb_high=orb_high,
        orb_low=orb_low,
        vwap=vwap,
        vwap_upper_1sd=u1,
        vwap_lower_1sd=l1,
        vwap_upper_2sd=u2,
        vwap_lower_2sd=l2,
        atr_15m=atr_15m,
        rvol_15m=rvol_15m,
        key_levels=key_levels,
        triggers=triggers,
        score=score,
    )
