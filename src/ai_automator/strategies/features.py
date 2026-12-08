"""Point-in-time market context shared by the rules playbook, backtester and live engine.

Every input frame must already be restricted to bars that have CLOSED at ``now`` (the replay
provider and ``RecordedMarket.closed`` both guarantee this), so nothing here can look ahead.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _atr(df: pd.DataFrame, n: int = 14) -> float:
    if len(df) < 2:
        return float((df["high"] - df["low"]).mean()) if len(df) else 0.0
    prev = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    return float(tr.ewm(alpha=1.0 / n, adjust=False).mean().iloc[-1])


def _rsi(close: pd.Series, n: int = 14) -> float:
    if len(close) < n + 1:
        return 50.0
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up.iloc[-1] / down.iloc[-1] if down.iloc[-1] > 0 else np.inf
    return float(100.0 - 100.0 / (1.0 + rs))


def _trend(close: float, ema: float, buffer: float) -> int:
    if close > ema + buffer:
        return 1
    if close < ema - buffer:
        return -1
    return 0


def daily_regime_features(prior_d: pd.DataFrame) -> dict:
    """Regime inputs from PRIOR daily bars only (no lookahead).

    er20: 20-session efficiency ratio |net move| / sum|daily moves| (1 = straight line).
    sma50: 50-session mean close. hv20: annualised 20-session close-to-close vol (%).
    hv_pctile: where today's hv20 sits within its own last 252 sessions (0..1).
    """
    out: dict = {"er20": None, "sma50": None, "hv20": None, "hv_pctile": None}
    c = prior_d["close"] if not prior_d.empty else pd.Series(dtype=float)
    if len(c) >= 21:
        path = c.diff().abs().tail(20).sum()
        out["er20"] = float(abs(c.iloc[-1] - c.iloc[-21]) / path) if path > 0 else 0.0
    if len(c) >= 50:
        out["sma50"] = float(c.tail(50).mean())
    if len(c) >= 21:
        lr = np.log(c).diff()
        hv = lr.rolling(20).std() * np.sqrt(252) * 100.0
        out["hv20"] = float(hv.iloc[-1])
        hist = hv.dropna().tail(252)
        if len(hist) >= 120:
            cur = hist.iloc[-1]  # mid-rank so ties (e.g. flat vol) sit at 0.5, not 1.0
            out["hv_pctile"] = float((hist < cur).mean() + 0.5 * (hist == cur).mean())
    return out


# Regime thresholds are fixed round numbers chosen up front (not fitted):
REGIME_HIGH_VOL_PCTILE = 0.8  # top fifth of the last year's realised vol
REGIME_TREND_ER = 0.3  # efficiency ratio above which the last month counts as trending


def _sessions_to_expiry(today: date, expiry: date | None, calendar=None) -> int | None:
    if expiry is None:
        return None
    from ai_automator.market_calendar import nse_calendar

    cal = calendar or nse_calendar()
    return cal.sessions_in(today + timedelta(days=1), expiry + timedelta(days=1))


@dataclass(frozen=True)
class MarketContext:
    symbol: str
    now: datetime
    spot: float
    atr15: float
    ema9_15: float
    ema21_15: float
    h1_trend: int  # +1 / -1 / 0 : last closed 1h bar vs EMA20(1h)
    d_trend: int  # +1 / -1 / 0 : previous daily close vs EMA20(1d), prior sessions only
    day_open: float
    orb_high: float | None
    orb_low: float | None
    sess_high: float
    sess_low: float
    twap: float  # session mean of 5m typical price (index has no volume -> no VWAP)
    rsi5: float
    last5_open: float
    last5_close: float
    prev_close: float | None
    gap_pct: float
    avg_range_pct_5d: float  # mean (H-L)/O of the 5 prior sessions
    avg_range_pct_20d: float
    trendiness: float  # |spot-open| / session range so far (1 = trend, 0 = chop)
    minutes_since_open: int
    atm_iv: float | None
    call_wall: float | None  # strike with max CE OI above spot
    put_wall: float | None  # strike with max PE OI below spot
    dte: int | None
    expiry: date | None
    strike_step: float
    d_atr: float = 0.0  # ATR(14) of prior daily bars
    d_high20: float | None = None  # prior 20-session high / low (breakout references)
    d_low20: float | None = None
    d_high10: float | None = None
    d_low10: float | None = None
    d_high5: float | None = None
    d_low5: float | None = None
    d_high55: float | None = None
    d_low55: float | None = None
    is_index: bool = True
    day_change_pct: float = 0.0  # spot vs previous close
    rs_vs_index: float | None = None  # day_change_pct minus the benchmark's (stocks)
    er20: float | None = None
    sma50: float | None = None
    hv20: float | None = None
    hv_pctile: float | None = None
    expiries: tuple = ()  # option expiries listed after today (ascending)
    expiry_ivs: tuple = ()  # ((expiry, ATM IV %), ...) for the expiries the chain carries
    # sessions s with today < s <= expiry, from the caller's calendar (live: NSE holidays;
    # backtest: the dataset's own days). None = not computed; the playbook falls back.
    sessions_to_expiry: int | None = None

    def iv_for(self, expiry: date) -> float | None:
        """ATM IV of a specific expiry (term structure); None when the chain lacks it."""
        for e, iv in self.expiry_ivs:
            if e == expiry:
                return iv
        return None

    @property
    def regime(self) -> str:
        """HIGH_VOL | TREND_UP | TREND_DOWN | RANGE | UNKNOWN, from prior daily bars only."""
        if self.er20 is None or self.sma50 is None:
            return "UNKNOWN"
        if self.hv_pctile is not None and self.hv_pctile >= REGIME_HIGH_VOL_PCTILE:
            return "HIGH_VOL"
        if self.er20 >= REGIME_TREND_ER:
            return "TREND_UP" if self.spot > self.sma50 else "TREND_DOWN"
        return "RANGE"

    def expiry_with_dte(self, lo: int, hi: int) -> date | None:
        today = self.now.date() if hasattr(self.now, "date") else self.now
        for e in self.expiries:
            if lo <= (e - today).days <= hi:
                return e
        return None

    @property
    def vol_ratio(self) -> float:
        """Recent realised range vs longer baseline (>1 expanding, <1 contracting)."""
        if self.avg_range_pct_20d <= 0:
            return 1.0
        return self.avg_range_pct_5d / self.avg_range_pct_20d

    @property
    def day_range(self) -> float:
        return self.sess_high - self.sess_low


def _valid_iv(iv: pd.Series) -> pd.Series:
    """Positive, finite IVs only (a feed's 0.0 means "no IV", not zero volatility)."""
    v = pd.to_numeric(iv, errors="coerce")
    return v[np.isfinite(v) & (v > 0)]


def infer_strike_step(strikes: pd.Series | list[float]) -> float:
    vals = np.sort(np.unique(np.asarray(strikes, dtype=float)))
    if len(vals) < 2:
        return 50.0
    diffs = np.diff(vals)
    diffs = diffs[diffs > 0]
    return float(pd.Series(diffs).mode().iloc[0]) if len(diffs) else 50.0


def build_context(
    symbol: str,
    now: datetime,
    c5: pd.DataFrame,
    c15: pd.DataFrame,
    c1h: pd.DataFrame,
    c1d: pd.DataFrame,
    chain: pd.DataFrame | None,
    is_index: bool = True,
    benchmark_change_pct: float | None = None,
) -> MarketContext | None:
    """Compute the point-in-time context. Frames: CLOSED bars only, indexed by bar start."""
    today = pd.Timestamp(now).date()
    if c5.empty or c15.empty or len(c15) < 25:
        return None
    t5 = c5[c5.index.date == today]
    t15 = c15[c15.index.date == today]
    if t5.empty or t15.empty:
        return None

    spot = float(t5["close"].iloc[-1])
    atr15 = _atr(c15.tail(60), 14)
    ema9 = float(_ema(c15["close"], 9).iloc[-1])
    ema21 = float(_ema(c15["close"], 21).iloc[-1])

    h1_trend = 0
    if len(c1h) >= 20:
        h_ema = float(_ema(c1h["close"], 20).iloc[-1])
        h1_trend = _trend(float(c1h["close"].iloc[-1]), h_ema, 0.1 * atr15)

    prior_d = c1d[c1d.index.date < today] if not c1d.empty else c1d
    d_trend = 0
    prev_close = None
    avg5 = avg20 = 0.0
    if len(prior_d) >= 5:
        prev_close = float(prior_d["close"].iloc[-1])
        rng = (prior_d["high"] - prior_d["low"]) / prior_d["open"] * 100.0
        avg5 = float(rng.tail(5).mean())
        avg20 = float(rng.tail(20).mean())
        if len(prior_d) >= 20:
            d_ema = float(_ema(prior_d["close"], 20).iloc[-1])
            d_trend = _trend(prev_close, d_ema, 0.002 * prev_close)

    day_open = float(t5["open"].iloc[0])
    orb_high = orb_low = None
    first = t15.iloc[0]
    if pd.Timestamp(t15.index[0]).hour == 9 and pd.Timestamp(t15.index[0]).minute == 15:
        orb_high, orb_low = float(first["high"]), float(first["low"])
    sess_high = float(t5["high"].max())
    sess_low = float(t5["low"].min())
    typical = (t5["high"] + t5["low"] + t5["close"]) / 3.0
    twap = float(typical.mean())
    rng_today = sess_high - sess_low
    trendiness = abs(spot - day_open) / rng_today if rng_today > 0 else 0.0
    gap_pct = (day_open - prev_close) / prev_close * 100.0 if prev_close else 0.0
    mins = (pd.Timestamp(now).hour * 60 + pd.Timestamp(now).minute) - (9 * 60 + 15)

    atm_iv = call_wall = put_wall = None
    dte = None
    expiry = None
    step = 50.0
    exps_all: tuple = ()
    expiry_ivs: list[tuple[date, float]] = []
    if chain is not None and not chain.empty:
        exps = sorted(
            e for e in chain["expiry"].unique() if date.fromisoformat(str(e)[:10]) > today
        )
        exps_all = tuple(date.fromisoformat(str(e)[:10]) for e in exps)
        if exps:
            exp = exps[0]
            expiry = date.fromisoformat(str(exp)[:10])
            dte = (expiry - today).days
            sub = chain[chain["expiry"] == exp]
            step = infer_strike_step(sub["strike"])
            atm_k = sub.iloc[(sub["strike"] - spot).abs().argsort()[:1]]["strike"].iloc[0]
            atm_rows = sub[sub["strike"] == atm_k]
            # Upstox sends 0.0 (not null) for an option it has no IV for: averaging that in
            # halved ATM IV and pulled credit strikes half an expected move closer
            atm_ivs = _valid_iv(atm_rows["iv"]) if "iv" in atm_rows else None
            if atm_ivs is not None and not atm_ivs.empty:
                atm_iv = float(atm_ivs.mean())
            if "oi" in sub:
                ce = sub[(sub["option_type"] == "CE") & (sub["strike"] > spot)]
                pe = sub[(sub["option_type"] == "PE") & (sub["strike"] < spot)]
                if not ce.empty and ce["oi"].max() > 0:
                    call_wall = float(ce.loc[ce["oi"].idxmax(), "strike"])
                if not pe.empty and pe["oi"].max() > 0:
                    put_wall = float(pe.loc[pe["oi"].idxmax(), "strike"])
        if "iv" in chain:
            for e in exps:
                es = chain[chain["expiry"] == e]
                k = es.iloc[(es["strike"] - spot).abs().argsort()[:1]]["strike"].iloc[0]
                iv = _valid_iv(es.loc[es["strike"] == k, "iv"])
                if not iv.empty:
                    expiry_ivs.append((date.fromisoformat(str(e)[:10]), float(iv.mean())))

    d_atr = _atr(prior_d.tail(40), 14) if len(prior_d) >= 5 else 0.0
    d_high20 = float(prior_d["high"].tail(20).max()) if len(prior_d) >= 20 else None
    d_low20 = float(prior_d["low"].tail(20).min()) if len(prior_d) >= 20 else None
    d_high10 = float(prior_d["high"].tail(10).max()) if len(prior_d) >= 10 else None
    d_low10 = float(prior_d["low"].tail(10).min()) if len(prior_d) >= 10 else None
    d_high5 = float(prior_d["high"].tail(5).max()) if len(prior_d) >= 5 else None
    d_low5 = float(prior_d["low"].tail(5).min()) if len(prior_d) >= 5 else None
    d_high55 = float(prior_d["high"].tail(55).max()) if len(prior_d) >= 55 else None
    d_low55 = float(prior_d["low"].tail(55).min()) if len(prior_d) >= 55 else None
    day_chg = (spot - prev_close) / prev_close * 100.0 if prev_close else 0.0
    rs = (
        day_chg - benchmark_change_pct
        if benchmark_change_pct is not None and not is_index
        else None
    )

    return MarketContext(
        symbol=symbol,
        now=now,
        spot=spot,
        atr15=atr15,
        ema9_15=ema9,
        ema21_15=ema21,
        h1_trend=h1_trend,
        d_trend=d_trend,
        day_open=day_open,
        orb_high=orb_high,
        orb_low=orb_low,
        sess_high=sess_high,
        sess_low=sess_low,
        twap=twap,
        rsi5=_rsi(c5["close"].tail(60), 14),
        last5_open=float(t5["open"].iloc[-1]),
        last5_close=spot,
        prev_close=prev_close,
        gap_pct=gap_pct,
        avg_range_pct_5d=avg5,
        avg_range_pct_20d=avg20,
        trendiness=trendiness,
        minutes_since_open=mins,
        atm_iv=atm_iv,
        call_wall=call_wall,
        put_wall=put_wall,
        dte=dte,
        expiry=expiry,
        strike_step=step,
        d_atr=d_atr,
        d_high20=d_high20,
        d_low20=d_low20,
        d_high10=d_high10,
        d_low10=d_low10,
        d_high5=d_high5,
        d_low5=d_low5,
        d_high55=d_high55,
        d_low55=d_low55,
        is_index=is_index,
        day_change_pct=day_chg,
        rs_vs_index=rs,
        expiries=exps_all,
        expiry_ivs=tuple(expiry_ivs),
        sessions_to_expiry=_sessions_to_expiry(now.date(), expiry),
        **daily_regime_features(prior_d),
    )
