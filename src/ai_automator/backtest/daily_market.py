"""Daily (EOD) market built from NSE F&O bhavcopies, for multi-year positional backtests.

Duck-types ``PlaybookMarket`` so ``run_playbook_backtest`` runs unchanged. Each trading day has
two snapshots:

* 09:15 ``open``  - every contract priced at its day open (gap risk for overnight positions;
  the expiry-day flatten-at-open exit of SWING_CREDIT happens here).
* 15:15 ``close`` - contracts priced at the day close; positional entries and close-only
  stops are judged here (live entries happen 14:30-15:20, so this is a ~15-60 min proxy).

Approximations (documented, conservative where possible):

* Bhavcopy has no bid/ask: a half-spread of ``max(0.05, pct * price)`` is modelled around the
  traded price (0.4% indices, 1.5% stocks), doubled for contracts that did not trade that day.
  Contracts that did not trade are never selected for new entries.
* An untraded contract's bhavcopy close is its last traded close carried forward (99.9% of
  2010-24 rows, often days old) and it has no open print. Since 2026-11-30 such contracts are
  re-priced with Black-Scholes at the snapshot spot, using the IV interpolated across that
  expiry's traded OTM strikes (``model_untraded``); before, a held spread's quiet wing was
  marked stale, which flattered MONTHLY_CONDOR and let spreads "lose" more than their width.
* ATM IV is implied from the ATM call/put closes (Black-Scholes, r = 6.5%).
* Underlying daily high/low/open come from the most-traded future scaled by spot/future close.
* ``h1_trend`` (last hourly close vs EMA20 of hourly bars, ~3 sessions) is proxied by
  spot vs the mean of the last 3 closes and today's midpoint.
* Stops/targets are only checked at the open and the close, never intraday.

Look-ahead: the 15:15 snapshot is the full-session close and high/low, so a decision
"at 15:15" sees the last 15 minutes and, with the default ``entry_fill="signal"``, fills on
the very print it decided on. ``EngineConfig(entry_fill="next_open")`` fixes contracts and
lots at the decision and fills at the next session's open instead: no fill on a print the
signal saw, at the cost of overnight gap risk live entries do not have. The truth for live
15:15 decisions lies between the two; neither is a timestamped replay.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ai_automator.backtest.engine import INDEX_SYMBOLS
from ai_automator.market_calendar import TradingCalendar, nse_calendar
from ai_automator.strategies.features import (
    MarketContext,
    _atr,
    _ema,
    _sessions_to_expiry,
    _trend,
    daily_regime_features,
    infer_strike_step,
)

IST = "Asia/Kolkata"
OPEN_T = (9, 15)
CLOSE_T = (15, 15)
_RISK_FREE = 0.065


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(
    spot: float, k: float, t: float, vol: float, call: bool, r: float = _RISK_FREE
) -> float:
    if t <= 0 or vol <= 0:
        return max(0.0, (spot - k) if call else (k - spot))
    sq = vol * math.sqrt(t)
    d1 = (math.log(spot / k) + (r + 0.5 * vol * vol) * t) / sq
    d2 = d1 - sq
    if call:
        return spot * _ncdf(d1) - k * math.exp(-r * t) * _ncdf(d2)
    return k * math.exp(-r * t) * _ncdf(-d2) - spot * _ncdf(-d1)


def implied_vol(price: float, spot: float, k: float, t: float, call: bool) -> float | None:
    """Bisection IV in percent; None when the price is outside no-arbitrage bounds."""
    if price <= 0 or t <= 0:
        return None
    lo, hi = 0.005, 3.0
    if not (bs_price(spot, k, t, lo, call) <= price <= bs_price(spot, k, t, hi, call)):
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if bs_price(spot, k, t, mid, call) > price:
            hi = mid
        else:
            lo = mid
    return 50.0 * (lo + hi)


def _ncdf_v(x: np.ndarray) -> np.ndarray:
    """Vectorised normal CDF (Abramowitz-Stegun 7.1.26 erf, |error| < 1.5e-7)."""
    z = np.abs(x) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (
        0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf = 1.0 - poly * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * erf)


def bs_price_v(
    spot: float, k: np.ndarray, t: np.ndarray, vol: np.ndarray, call: np.ndarray
) -> np.ndarray:
    k, t, vol = (np.asarray(a, dtype=float) for a in (k, t, vol))
    call = np.asarray(call, dtype=bool)
    tt = np.maximum(t, 1e-9)
    vv = np.maximum(vol, 1e-6)
    sq = vv * np.sqrt(tt)
    d1 = (np.log(spot / k) + (_RISK_FREE + 0.5 * vv * vv) * tt) / sq
    d2 = d1 - sq
    disc = k * np.exp(-_RISK_FREE * tt)
    c = spot * _ncdf_v(d1) - disc * _ncdf_v(d2)
    p = disc * _ncdf_v(-d2) - spot * _ncdf_v(-d1)
    out = np.where(call, c, p)
    intrinsic = np.where(call, np.maximum(0.0, spot - k), np.maximum(0.0, k - spot))
    return np.where((t <= 0) | (vol <= 0), intrinsic, out)


def implied_vol_v(
    price: np.ndarray, spot: float, k: np.ndarray, t: np.ndarray, call: np.ndarray
) -> np.ndarray:
    """Vectorised bisection IV (decimal); NaN where the price is outside no-arb bounds."""
    price = np.asarray(price, dtype=float)
    lo = np.full(price.shape, 0.005)
    hi = np.full(price.shape, 3.0)
    ok = (
        (price > 0)
        & (t > 0)
        & (bs_price_v(spot, k, t, lo, call) <= price)
        & (price <= bs_price_v(spot, k, t, hi, call))
    )
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        above = bs_price_v(spot, k, t, mid, call) > price
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    return np.where(ok, 0.5 * (lo + hi), np.nan)


def model_untraded_prices(
    spot: float,
    strikes: np.ndarray,
    is_call: np.ndarray,
    t: np.ndarray,
    expiry_key: np.ndarray,
    px: np.ndarray,
    traded: np.ndarray,
) -> np.ndarray:
    """Black-Scholes prices for contracts with no trade at this print.

    Bhavcopy carries an untraded contract's last traded close forward unchanged (often days
    old) and has no open print for it at all, so marking a spread's quiet wing at that price
    after a gap misstates the spread (it can even lose more than its width). Each untraded
    contract is instead priced at the current spot with the IV interpolated across strikes
    from that expiry's traded out-of-the-money options (flat beyond the last traded strike).
    Returns NaN where an expiry has no usable traded IV.
    """
    out = np.full(len(px), np.nan)
    for e in np.unique(expiry_key[~traded]):
        m = expiry_key == e
        otm = traded & m & ((is_call & (strikes >= spot)) | (~is_call & (strikes <= spot)))
        if not otm.any():
            otm = traded & m
        if not otm.any():
            continue
        iv = implied_vol_v(px[otm], spot, strikes[otm], t[otm], is_call[otm])
        good = np.isfinite(iv)
        if not good.any():
            continue
        ks, inv = np.unique(strikes[otm][good], return_inverse=True)  # sorted, one per strike
        ivs = np.bincount(inv, weights=iv[good]) / np.bincount(inv)
        tgt = m & ~traded
        vol = np.interp(strikes[tgt], ks, ivs)
        out[tgt] = bs_price_v(spot, strikes[tgt], t[tgt], vol, is_call[tgt])
    return out


# A traded print is "bad" when its IV sits this far from the median IV of the nearest traded
# strikes of the same expiry and type (relative + absolute, decimal vol), or breaks no-arb.
BAD_PRINT_REL = 0.35
BAD_PRINT_ABS = 0.02


def bad_print_mask(g: pd.DataFrame, d: date, spot_close: float, spot_open: float) -> np.ndarray:
    """Flag traded contracts whose close or open print is off the local volatility smile.

    Bhavcopy closes/opens can be a single odd-lot trade (e.g. a FINNIFTY 25200 PE close of 199
    on a 200-wide spread, or an open print below the next-lower strike's). Selling or
    marking at such a print books profit no order could have earned. A traded print is bad if
    its IV is more than ``BAD_PRINT_REL`` x median + ``BAD_PRINT_ABS`` away from the rolling
    median IV of the 5 nearest traded strikes (same expiry and type), or if it has time
    value but no IV exists (outside no-arbitrage bounds) within 25% of spot.
    """
    n = len(g)
    bad = np.zeros(n, dtype=bool)
    if n == 0:
        return bad
    traded = g["volume"].to_numpy() > 0
    k = g["strike"].to_numpy(dtype=float)
    call = (g["option_type"] == "CE").to_numpy()
    days = np.array([(e - d).days for e in g["expiry"]], dtype=float)
    groups = pd.Series(
        [f"{e}|{ot}" for e, ot in zip(g["expiry"], g["option_type"], strict=True)]
    ).to_numpy()
    for col, spot, tt in (("close", spot_close, 0.01), ("open", spot_open, 0.25)):
        if spot <= 0 or col not in g:
            continue
        px = g[col].to_numpy(dtype=float)
        t = (np.maximum(days, 0.0) + tt) / 365.0
        iv = np.full(n, np.nan)
        # OTM and near-ATM only: deep ITM prices are mostly intrinsic and their IV is noise
        # (the strategies never trade them)
        near_otm = np.where(call, k >= 0.98 * spot, k <= 1.02 * spot)
        m = traded & (px > 0) & (days > 0) & near_otm
        if not m.any():
            continue
        iv[m] = implied_vol_v(px[m], spot, k[m], t[m], call[m])
        intrinsic = np.where(call, np.maximum(0.0, spot - k), np.maximum(0.0, k - spot))
        bad |= m & np.isnan(iv) & (px > intrinsic + 0.5) & (np.abs(k / spot - 1) < 0.25)
        for key in np.unique(groups[m]):
            idx = np.flatnonzero((groups == key) & ~np.isnan(iv))
            if len(idx) < 3:
                continue
            order = idx[np.argsort(k[idx])]
            vals = pd.Series(iv[order])
            med = vals.rolling(5, center=True, min_periods=3).median().to_numpy()
            dev = np.abs(vals.to_numpy() - med)
            bad[order] |= dev > (BAD_PRINT_REL * med + BAD_PRINT_ABS)
    return bad


def _ts(d: date, hm: tuple[int, int]) -> pd.Timestamp:
    return pd.Timestamp(datetime(d.year, d.month, d.day, hm[0], hm[1])).tz_localize(IST)


def contract_symbol(sym: str, expiry: date, strike: float, ot: str) -> str:
    return f"{sym}|{expiry.isoformat()}|{strike:g}|{ot}"


class _LazyQuotes(Mapping):
    """``(contract_symbol, snap_ns) -> (bid, ask, ltp)`` built per (symbol, day) on first use."""

    def __init__(self, mkt: DailyMarket) -> None:
        self._mkt = mkt
        self._cache: dict[tuple[str, int], dict[str, tuple[float, float, float]]] = {}

    def _bucket(self, sym: str, snap_ns: int) -> dict[str, tuple[float, float, float]]:
        key = (sym, snap_ns)
        if key not in self._cache:
            snap = pd.Timestamp(snap_ns, tz="UTC").tz_convert(IST)
            self._cache[key] = self._mkt._quotes_for(sym, snap)
        return self._cache[key]

    def __getitem__(self, key: tuple[str, int]) -> tuple[float, float, float]:
        cs, snap_ns = key
        q = self._bucket(cs.split("|", 1)[0], snap_ns).get(cs)
        if q is None:
            raise KeyError(key)
        return q

    def __iter__(self) -> Iterator:  # not needed by the engine
        return iter(())

    def __len__(self) -> int:
        return 0


class DailyMarket:
    def __init__(
        self,
        dataset: Path | str = "data/nse_bhavcopy/fo_daily.parquet",
        symbols: list[str] | None = None,
        start: date | None = None,
        end: date | None = None,
        index_half_spread_pct: float = 0.004,
        stock_half_spread_pct: float = 0.015,
        model_untraded: bool = True,
        filter_bad_prints: bool = True,
    ) -> None:
        df = pd.read_parquet(dataset)
        if symbols:
            df = df[df["symbol"].isin(symbols)]
        self.model_untraded = model_untraded
        # off-smile / no-arb traded prints are treated as untraded (model-priced, never picked)
        self.filter_bad_prints = filter_bad_prints
        self._bad_masks: dict[tuple[str, date], np.ndarray | None] = {}
        self._clean_recent: dict[tuple[str, date], pd.DataFrame] = {}
        self.n_bad_prints = 0
        self.index_hs = index_half_spread_pct
        self.stock_hs = stock_half_spread_pct
        futs = df[df["inst"].isin(["IDF", "STF"])]
        opts = df[df["inst"].isin(["IDO", "STO"])].copy()
        opts = opts[opts["option_type"].isin(["CE", "PE"])]
        self.symbols = sorted(opts["symbol"].unique())

        # underlying daily bars from the most-traded future, scaled to spot
        f = futs.sort_values("volume").groupby(["symbol", "date"]).tail(1)
        f = f[f["close"] > 0]
        scale = f["underlying"] / f["close"]
        bars = pd.DataFrame(
            {
                "symbol": f["symbol"].to_numpy(),
                "date": f["date"].to_numpy(),
                "open": (f["open"] * scale).to_numpy(),
                "high": np.maximum((f["high"] * scale).to_numpy(), f["underlying"].to_numpy()),
                "low": np.minimum((f["low"] * scale).to_numpy(), f["underlying"].to_numpy()),
                "close": f["underlying"].to_numpy(),
            }
        )
        bars.loc[bars["open"] <= 0, "open"] = bars["close"]
        self.daily: dict[str, pd.DataFrame] = {
            s: g.drop(columns="symbol").set_index("date").sort_index()
            for s, g in bars.groupby("symbol")
        }

        opts = opts.sort_values(["symbol", "date", "expiry", "option_type", "strike"])
        self._opts = opts.reset_index(drop=True)
        keys = self._opts["symbol"].astype(str) + "|" + self._opts["date"].astype(str)
        change = keys.ne(keys.shift()).to_numpy()
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], len(self._opts))
        self._slices: dict[tuple[str, date], tuple[int, int]] = {}
        sym_arr = self._opts["symbol"].to_numpy()
        date_arr = self._opts["date"].to_numpy()
        for a, b in zip(starts, ends, strict=True):
            self._slices[(str(sym_arr[a]), date_arr[a])] = (int(a), int(b))

        days = sorted({d for (_s, d) in self._slices})
        # every bhavcopy day is an NSE session: the engine's exact session calendar
        self.session_days: set[date] = set(days)
        # the strategies count sessions to expiry on these exact days, not the live
        # holiday list (which only knows recent years' movable holidays)
        base = nse_calendar()
        self.calendar = TradingCalendar(
            base.holidays, base.special, base.known_years, observed=self.session_days
        )
        if start:
            days = [d for d in days if d >= start]
        if end:
            days = [d for d in days if d <= end]
        self.trading_days: list[date] = days
        self.quote = _LazyQuotes(self)
        self._chain_cache: dict[tuple[str, int], pd.DataFrame] = {}
        self._ctx_cache: dict[tuple[str, date], MarketContext | None] = {}

    # ------------------------------------------------------------------ raw slices
    def _day_opts(self, sym: str, d: date) -> pd.DataFrame | None:
        sl = self._slices.get((sym, d))
        if sl is None:
            return None
        g = self._opts.iloc[sl[0] : sl[1]]
        if not self.filter_bad_prints:
            return g
        key = (sym, d)
        cached = self._clean_recent.get(key)
        if cached is not None:
            return cached
        if key not in self._bad_masks:
            bar = self.daily.get(sym)
            sc = float(g["underlying"].iloc[0])
            so = float(bar.at[d, "open"]) if bar is not None and d in bar.index else sc
            if bar is not None and d in bar.index:
                sc = float(bar.at[d, "close"])
            mask = bad_print_mask(g, d, sc, so)
            self._bad_masks[key] = mask if mask.any() else None
            self.n_bad_prints += int(mask.sum())
        mask = self._bad_masks[key]
        if mask is None:
            return g
        g = g.copy()
        g.loc[g.index[mask], "volume"] = 0
        if len(self._clean_recent) >= 32:  # small LRU: the engine walks days in order
            self._clean_recent.pop(next(iter(self._clean_recent)))
        self._clean_recent[key] = g
        return g

    def _half_spread(self, sym: str, px: np.ndarray, traded: np.ndarray) -> np.ndarray:
        pct = self.index_hs if sym in INDEX_SYMBOLS else self.stock_hs
        hs = np.maximum(0.05, px * pct) * np.where(traded, 1.0, 2.0)
        return np.round(hs / 0.05) * 0.05

    def _priced(self, sym: str, snap: pd.Timestamp) -> pd.DataFrame | None:
        d = snap.date()
        g = self._day_opts(sym, d)
        if g is None:
            return None
        is_open = (snap.hour, snap.minute) == OPEN_T
        px = (g["open"] if is_open else g["close"]).to_numpy(dtype=float)
        traded = g["volume"].to_numpy() > 0
        bar = self.daily.get(sym)
        if bar is not None and d in bar.index:
            spot = float(bar.at[d, "open"] if is_open else bar.at[d, "close"])
        else:
            spot = float(g["underlying"].iloc[0])
        if self.model_untraded and (~traded).any():
            days = np.array([(e - d).days for e in g["expiry"]], dtype=float)
            t = (np.maximum(days, 0.0) + (0.25 if is_open else 0.01)) / 365.0
            model = model_untraded_prices(
                spot,
                g["strike"].to_numpy(dtype=float),
                (g["option_type"] == "CE").to_numpy(),
                t,
                days,
                px,
                traded,
            )
            use = ~traded & np.isfinite(model)
            px = np.where(use, np.maximum(0.05, np.round(model / 0.05) * 0.05), px)
        keep = px > 0
        if is_open and not self.model_untraded:
            keep &= traded  # an untraded contract has no real open print
        g = g[keep]
        px, traded = px[keep], traded[keep]
        hs = self._half_spread(sym, px, traded)
        return pd.DataFrame(
            {
                "contract_symbol": [
                    contract_symbol(sym, e, k, ot)
                    for e, k, ot in zip(g["expiry"], g["strike"], g["option_type"], strict=True)
                ],
                "expiry": [e.isoformat() for e in g["expiry"]],
                "strike": g["strike"].to_numpy(dtype=float),
                "option_type": g["option_type"].to_numpy(),
                "ltp": px,
                "bid": np.where(traded, np.maximum(0.05, px - hs), 0.0),
                "ask": np.where(traded, px + hs, 0.0),
                "q_bid": np.maximum(0.05, px - hs),
                "q_ask": px + hs,
                "oi": g["oi"].to_numpy(),
                "iv": np.nan,
                "delta": np.nan,
                "lot_size": g["lot_size"].to_numpy(dtype=int),
                "spot_price": spot,
            }
        )

    def _quotes_for(self, sym: str, snap: pd.Timestamp) -> dict[str, tuple[float, float, float]]:
        p = self._priced(sym, snap)
        if p is None:
            return {}
        return {
            cs: (b, a, lt)
            for cs, b, a, lt in zip(
                p["contract_symbol"], p["q_bid"], p["q_ask"], p["ltp"], strict=True
            )
        }

    # ------------------------------------------------------------------ intraday stress
    def day_spot_ohlc(self, sym: str, d: date) -> tuple[float, float, float, float] | None:
        bar = self.daily.get(sym)
        if bar is None or d not in bar.index:
            return None
        r = bar.loc[d]
        return float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])

    def day_leg_prints(self, sym: str, d: date) -> dict[str, tuple[float, float, float, bool]]:
        """contract symbol -> (high, low, close, traded) for the day, from the bhavcopy.

        An untraded row's close is the last traded close carried forward (possibly days
        old), so with ``model_untraded`` it is replaced by today's modelled close, as the
        close snapshot prices it; the stress implies each leg's vol from this close."""
        g = self._day_opts(sym, d)
        if g is None:
            return {}
        close = g["close"].to_numpy(dtype=float)
        traded = g["volume"].to_numpy() > 0
        bar = self.daily.get(sym)
        if self.model_untraded and (~traded).any() and bar is not None and d in bar.index:
            days = np.array([(e - d).days for e in g["expiry"]], dtype=float)
            model = model_untraded_prices(
                float(bar.at[d, "close"]),
                g["strike"].to_numpy(dtype=float),
                (g["option_type"] == "CE").to_numpy(),
                (np.maximum(days, 0.0) + 0.01) / 365.0,
                days,
                close,
                traded,
            )
            use = ~traded & np.isfinite(model)
            close = np.where(use, np.maximum(0.05, np.round(model / 0.05) * 0.05), close)
        return {
            contract_symbol(sym, e, k, ot): (float(h), float(lo), float(c), bool(t))
            for e, k, ot, h, lo, c, t in zip(
                g["expiry"],
                g["strike"],
                g["option_type"],
                g["high"],
                g["low"],
                close,
                traded,
                strict=True,
            )
        }

    def leg_half_spread(self, sym: str, px: float, traded: bool) -> float:
        return float(self._half_spread(sym, np.array([px]), np.array([traded]))[0])

    # ------------------------------------------------------------------ engine interface
    def day_bar_closes(self, sym: str, day: date) -> list[pd.Timestamp]:
        if (sym, day) not in self._slices:
            return []
        return [_ts(day, OPEN_T), _ts(day, CLOSE_T)]

    def _snaps(self, sym: str, d: date) -> list[pd.Timestamp]:
        return self.day_bar_closes(sym, d)

    def snapshot_at_or_before(self, sym: str, now: pd.Timestamp) -> pd.Timestamp | None:
        c = [s for s in self._snaps(sym, now.date()) if s <= now]
        return c[-1] if c else None

    def snapshot_at_or_after(self, sym: str, when: pd.Timestamp) -> pd.Timestamp | None:
        # fills are taken at the snapshot just triggered (+latency stays inside that print)
        c = [s for s in self._snaps(sym, when.date()) if s >= when - pd.Timedelta(minutes=15)]
        return c[0] if c else None

    def chain_at(self, sym: str, snap: pd.Timestamp) -> pd.DataFrame | None:
        key = (sym, snap.value)
        if key not in self._chain_cache:
            p = self._priced(sym, snap)
            if p is None:
                return None
            self._chain_cache[key] = p
        return self._chain_cache[key]

    def closed(self, sym: str, tf: str, now: pd.Timestamp, tail: int | None = None) -> pd.DataFrame:
        bar = self.daily.get(sym)
        if bar is None:
            return pd.DataFrame(columns=["open", "high", "low", "close"])
        if tf == "1d":
            out = bar[bar.index < now.date()]
            return out.tail(tail) if tail else out
        snap = self.snapshot_at_or_before(sym, now)
        d = now.date()
        if snap is None or d not in bar.index:
            return pd.DataFrame(columns=["open", "high", "low", "close"])
        px = float(bar.at[d, "open"] if (snap.hour, snap.minute) == OPEN_T else bar.at[d, "close"])
        return pd.DataFrame({"open": [px], "high": [px], "low": [px], "close": [px]}, index=[snap])

    # ------------------------------------------------------------------ context
    @staticmethod
    def _expiry_atm_iv(sub: pd.DataFrame, spot: float, dte: int) -> float | None:
        t = dte / 365.0
        ivs = []
        for k in sorted(sub["strike"].unique(), key=lambda x: abs(x - spot))[:2]:
            for ot in ("CE", "PE"):
                row = sub[(sub["strike"] == k) & (sub["option_type"] == ot)]
                if row.empty:
                    continue
                iv = implied_vol(float(row["ltp"].iloc[0]), spot, float(k), t, ot == "CE")
                if iv is not None:
                    ivs.append(iv)
        return float(np.median(ivs)) if ivs else None

    def _atm_iv(
        self, chain: pd.DataFrame, spot: float, today: date
    ) -> tuple[float | None, int | None, date | None, float, tuple]:
        """Front-expiry ATM IV, DTE, expiry, strike step, plus ATM IV per expiry <= 60 DTE."""
        exps = sorted(e for e in chain["expiry"].unique() if date.fromisoformat(e) > today)
        if not exps:
            return None, None, None, 50.0, ()
        exp = date.fromisoformat(exps[0])
        sub = chain[chain["expiry"] == exps[0]]
        step = infer_strike_step(sub["strike"])
        dte = (exp - today).days
        front = self._expiry_atm_iv(sub, spot, dte)
        per: list[tuple[date, float]] = [] if front is None else [(exp, front)]
        for e in exps[1:]:
            ed = date.fromisoformat(e)
            if (ed - today).days > 60:
                break
            iv = self._expiry_atm_iv(chain[chain["expiry"] == e], spot, (ed - today).days)
            if iv is not None:
                per.append((ed, iv))
        return front, dte, exp, step, tuple(per)

    def day_change_pct(self, sym: str, now: pd.Timestamp) -> float | None:
        bar = self.daily.get(sym)
        d = now.date()
        if bar is None or d not in bar.index:
            return None
        prior = bar[bar.index < d]
        if prior.empty:
            return None
        prev = float(prior["close"].iloc[-1])
        return (float(bar.at[d, "close"]) - prev) / prev * 100.0

    def context(self, sym: str, now: pd.Timestamp) -> MarketContext | None:
        if (now.hour, now.minute) != CLOSE_T:
            return None  # only positional (near-close) decisions are modelled
        d = now.date()
        key = (sym, d)
        if key in self._ctx_cache:
            return self._ctx_cache[key]
        self._ctx_cache[key] = ctx = self._build_context(sym, now)
        return ctx

    def _build_context(self, sym: str, now: pd.Timestamp) -> MarketContext | None:
        d = now.date()
        bar = self.daily.get(sym)
        chain = self.chain_at(sym, now)
        if bar is None or chain is None or chain.empty or d not in bar.index:
            return None
        prior = bar[bar.index < d]
        if len(prior) < 20:
            return None
        today = bar.loc[d]
        spot = float(today["close"])
        d_atr = _atr(prior.tail(40), 14)
        atr15 = d_atr / 5.0
        prev_close = float(prior["close"].iloc[-1])
        rng = (prior["high"] - prior["low"]) / prior["open"] * 100.0
        d_ema = float(_ema(prior["close"], 20).iloc[-1])
        d_trend = _trend(prev_close, d_ema, 0.002 * prev_close)
        mid = 0.5 * (float(today["high"]) + float(today["low"]))
        h_ref = (float(prior["close"].tail(3).sum()) + mid) / 4.0
        h1_trend = _trend(spot, h_ref, 0.1 * atr15)
        atm_iv, dte, exp, step, expiry_ivs = self._atm_iv(chain, spot, d)
        call_wall = put_wall = None
        if exp is not None:
            sub = chain[chain["expiry"] == exp.isoformat()]
            ce = sub[(sub["option_type"] == "CE") & (sub["strike"] > spot)]
            pe = sub[(sub["option_type"] == "PE") & (sub["strike"] < spot)]
            if not ce.empty and ce["oi"].max() > 0:
                call_wall = float(ce.loc[ce["oi"].idxmax(), "strike"])
            if not pe.empty and pe["oi"].max() > 0:
                put_wall = float(pe.loc[pe["oi"].idxmax(), "strike"])
        day_open = float(today["open"])
        hi, lo = float(today["high"]), float(today["low"])
        day_chg = (spot - prev_close) / prev_close * 100.0
        is_index = sym in INDEX_SYMBOLS
        bench = None if is_index else self.day_change_pct("NIFTY", now)
        return MarketContext(
            symbol=sym,
            now=now.to_pydatetime(),
            spot=spot,
            atr15=atr15,
            ema9_15=spot,
            ema21_15=spot,
            h1_trend=h1_trend,
            d_trend=d_trend,
            day_open=day_open,
            orb_high=None,
            orb_low=None,
            sess_high=hi,
            sess_low=lo,
            twap=(hi + lo + spot) / 3.0,
            rsi5=50.0,
            last5_open=spot,
            last5_close=spot,
            prev_close=prev_close,
            gap_pct=(day_open - prev_close) / prev_close * 100.0,
            avg_range_pct_5d=float(rng.tail(5).mean()),
            avg_range_pct_20d=float(rng.tail(20).mean()),
            trendiness=abs(spot - day_open) / (hi - lo) if hi > lo else 0.0,
            minutes_since_open=(CLOSE_T[0] * 60 + CLOSE_T[1]) - (9 * 60 + 15),
            atm_iv=atm_iv,
            call_wall=call_wall,
            put_wall=put_wall,
            dte=dte,
            expiry=exp,
            strike_step=step,
            d_atr=d_atr,
            d_high20=float(prior["high"].tail(20).max()),
            d_low20=float(prior["low"].tail(20).min()),
            d_high10=float(prior["high"].tail(10).max()),
            d_low10=float(prior["low"].tail(10).min()),
            d_high5=float(prior["high"].tail(5).max()),
            d_low5=float(prior["low"].tail(5).min()),
            d_high55=float(prior["high"].tail(55).max()) if len(prior) >= 55 else None,
            d_low55=float(prior["low"].tail(55).min()) if len(prior) >= 55 else None,
            is_index=is_index,
            day_change_pct=day_chg,
            rs_vs_index=(day_chg - bench) if bench is not None else None,
            expiry_ivs=expiry_ivs,
            sessions_to_expiry=_sessions_to_expiry(d, exp, self.calendar),
            expiries=tuple(
                sorted(date.fromisoformat(e) for e in chain["expiry"].unique() if e > d.isoformat())
            ),
            **daily_regime_features(prior.tail(300)),
        )
