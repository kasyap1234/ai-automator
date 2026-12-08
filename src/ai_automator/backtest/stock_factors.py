"""Equity-factor strategies on NSE single-stock futures (pre-registered research).

Research module (see docs/strategy-review-stock-factors-2026-12-05.md). Question: do cross-
sectional momentum / reversal / 52-week-high strategies on NSE stock futures add a durable,
low-correlation return source to the live book (SWING_CREDIT + FAR_STRANGLE)?

Pipeline
--------
1. ``build-panel``: every FUTSTK contract from the raw bhavcopies (old 2010-2024 and UDiFF
   2024-2026 formats) -> ``data/nse_bhavcopy/stk_fut_daily.parquet`` (point in time, includes
   stocks later dropped from F&O). Old files have no lot size, so it is derived from turnover.
2. Continuous returns: hold the near-month contract, roll at the close 3 sessions before its
   expiry; daily returns are always same-contract (roll gaps never enter). Corporate-action
   days (same-contract |move| > 20% with a lot-size change or a price ratio near a simple
   fraction) are excluded.
3. Pre-registered strategies (signal on closes up to t, fill at the t+1 open, universe = top
   100 by trailing 20-session median turnover, quintiles):
   MOM_12_1 (monthly), REV_5D (weekly), HIGH_52W (monthly).
4. Factor level (fractional notional, 1x long + 1x short) and tradable level (whole lots on
   INR 4L / 10L / 25L, 20% margin, 60% margin cap), plus a long-only cash-equity proxy.
5. Dev 2011-2019 selects; confirmation windows are only reported. The best-on-dev strategy
   is combined with the live NSE book (reuses ``mcx_trend`` combination code).

Usage::

    uv run python -m ai_automator.backtest.stock_factors build-panel
    uv run python -m ai_automator.backtest.stock_factors report
    uv run python -m ai_automator.backtest.stock_factors report --skip-nse   # no NSE book run

``report`` writes ``data/nse_bhavcopy/stock_factors/report.json`` and prints the tables.
The NSE live-book daily P&L is cached in ``data/nse_bhavcopy/stock_factors/nse_live_daily.json``
(delete it to recompute; the run takes several minutes and ~2 GB of RAM).
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ai_automator.data.nse_bhavcopy import RAW_DIR, _nice_lot, _old_dates

PANEL = Path("data/nse_bhavcopy/stk_fut_daily.parquet")
OUT_DIR = Path("data/nse_bhavcopy/stock_factors")
NSE_CACHE = OUT_DIR / "nse_live_daily.json"

ROLL_SESSIONS_BEFORE_EXPIRY = 3
CA_MOVE_THRESHOLD = 0.20
UNIVERSE_SIZE = 100
QUINTILE = 20  # names per quintile of a 100-name universe
MIN_HISTORY = 260
TRADING_DAYS = 252.0
FACTOR_CAPITAL_INR = 1.0e7  # reference capital for the fractional factor level (brokerage ~0)
MARGIN_PCT = 0.20
MARGIN_CAP_PCT = 0.60
# Futures-derived returns exclude the net carry (rate minus dividend yield). It is added back
# only in the cash-equity proxy so that proxy is comparable with NIFTY *price* returns (neither
# includes dividends). A flat 5.5% ignores the rate cycle; it cancels against the equal-weight
# universe but not against NIFTY.
CASH_CARRY_PCT = 5.5

PERIODS = [
    ("2011-19", "2011-01-01", "2019-12-31"),
    ("2020-Jul24", "2020-01-01", "2024-07-31"),
    ("Jul24-Nov26", "2024-08-01", "2026-11-30"),
    ("Nov24-Nov26", "2024-11-20", "2026-11-30"),
]
STRATEGIES = ("MOM_12_1", "REV_5D", "HIGH_52W")
SCHEDULE = {"MOM_12_1": "monthly", "REV_5D": "weekly", "HIGH_52W": "monthly"}


# ------------------------------------------------------------------------------ panel build
def _read_old_stk(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["INSTRUMENT"].astype(str).str.strip() == "FUTSTK"]
    if df.empty:
        return pd.DataFrame()
    contracts = df["CONTRACTS"].astype(float)
    turnover = df["VAL_INLAKH"].astype(float) * 1e5
    avg_px = (df["OPEN"] + df["HIGH"] + df["LOW"] + df["CLOSE"]) / 4.0
    ok = (contracts > 0) & (avg_px > 0)
    raw = (turnover / (contracts * avg_px)).where(ok)
    lot = raw.map(lambda v: _nice_lot(v, False) if pd.notna(v) and v > 0 else np.nan)
    return pd.DataFrame(
        {
            "date": _old_dates(df["TIMESTAMP"]),
            "symbol": df["SYMBOL"].astype(str).str.strip(),
            "expiry": _old_dates(df["EXPIRY_DT"]),
            "open": df["OPEN"].astype(float),
            "high": df["HIGH"].astype(float),
            "low": df["LOW"].astype(float),
            "close": df["CLOSE"].astype(float),
            "settle": df["SETTLE_PR"].astype(float),
            "oi": df["OPEN_INT"].astype(float),
            "contracts": contracts,
            "turnover": turnover,
            "lot_size": lot.astype(float),
            "lot_actual": False,
        }
    )


_UDIFF_COLS = [
    "TradDt",
    "FinInstrmTp",
    "TckrSymb",
    "XpryDt",
    "OpnPric",
    "HghPric",
    "LwPric",
    "ClsPric",
    "SttlmPric",
    "OpnIntrst",
    "TtlTradgVol",
    "TtlTrfVal",
    "NewBrdLotQty",
]


def _read_udiff_stk(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=_UDIFF_COLS)
    df = df[df["FinInstrmTp"] == "STF"]
    if df.empty:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "date": pd.to_datetime(df["TradDt"]).dt.date,
            "symbol": df["TckrSymb"].astype(str).str.strip(),
            "expiry": pd.to_datetime(df["XpryDt"]).dt.date,
            "open": df["OpnPric"].astype(float),
            "high": df["HghPric"].astype(float),
            "low": df["LwPric"].astype(float),
            "close": df["ClsPric"].astype(float),
            "settle": df["SttlmPric"].astype(float),
            "oi": df["OpnIntrst"].astype(float),
            "contracts": df["TtlTradgVol"].astype(float),
            "turnover": df["TtlTrfVal"].astype(float),
            "lot_size": df["NewBrdLotQty"].astype(float),
            "lot_actual": True,
        }
    )


def _read_any(path: Path) -> pd.DataFrame:
    return _read_old_stk(path) if path.name.startswith("fo_old_") else _read_udiff_stk(path)


def build_panel(raw_dir: Path = RAW_DIR, out_path: Path = PANEL, workers: int = 6) -> int:
    files = sorted(raw_dir.glob("fo_old_*.csv.zip")) + sorted(raw_dir.glob("fo_2*.csv.zip"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        frames = [f for f in ex.map(_read_any, files, chunksize=32) if not f.empty]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["expiry"] = pd.to_datetime(df["expiry"])
    df = df.sort_values(["symbol", "date", "expiry"]).reset_index(drop=True)
    df = df.drop_duplicates(["symbol", "date", "expiry"], keep="last")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return len(df)


# -------------------------------------------------------------------------- continuous series
def _stable_lot(panel: pd.DataFrame) -> pd.Series:
    """Per (symbol, date) lot size: actual (UDiFF) or the 11-session rolling median of the
    turnover-derived value (old files). Returns a Series indexed like ``panel``."""
    g = (
        panel.dropna(subset=["lot_size"])
        .sort_values("contracts")
        .groupby(["symbol", "date"], sort=False)
        .agg(lot=("lot_size", "last"), actual=("lot_actual", "last"))
        .reset_index()
        .sort_values(["symbol", "date"])
    )
    med = g.groupby("symbol")["lot"].transform(
        lambda s: s.rolling(11, center=True, min_periods=3).median()
    )
    g["lot"] = np.where(g["actual"], g["lot"], med)
    return g.set_index(["symbol", "date"])["lot"]


# Ratio-only corporate-action detection is deliberately strict: genuine crashes (Mar 2020,
# Adani Feb 2023, the 4 Jun 2024 election day) land near 3/4, 2/3, 4/5, so loose tolerances
# or loose fractions would delete real losses. Looser matches need lot-size evidence.
_STRICT_FRACTIONS = (
    1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 1 / 20, 1 / 50, 1 / 100, 2 / 3,
    2.0, 3.0, 4.0, 5.0, 10.0, 1.5,
)  # fmt: skip
RATIO_TOL = 0.005
MARKET_SHOCK_NAMES = 10  # ratio-only match is ignored when this many names move >10% that day


def fraction_ratio(ratio: float, tol: float = RATIO_TOL) -> bool:
    """True when ``ratio`` (new/old price) is within ``tol`` of a simple split/bonus fraction."""
    if not (ratio > 0) or math.isinf(ratio):
        return False
    return any(abs(ratio / f - 1.0) <= tol for f in _STRICT_FRACTIONS)


def lot_confirms(ratio: float, lot_new: float, lot_old: float) -> bool:
    """Lot size moved >15% in the direction that conserves contract value (lot x price)."""
    if not (np.isfinite(lot_new) and np.isfinite(lot_old) and lot_old > 0 and ratio > 0):
        return False
    lr = lot_new / lot_old
    return abs(lr - 1.0) > 0.15 and 0.75 <= lr * ratio <= 1.33


@dataclass
class ContinuousData:
    dates: pd.DatetimeIndex
    symbols: list[str]
    open_: np.ndarray  # (T, S) open of the contract held on that day
    close: np.ndarray
    r_co: np.ndarray  # same-contract close(t-1) -> open(t); 0 where unavailable / excluded
    r_oc: np.ndarray  # same-contract open(t) -> close(t)
    r_cc: np.ndarray  # same-contract close-to-close (compounded from r_co, r_oc)
    prev_close: np.ndarray  # same-contract close on the previous session (NaN if none)
    avail: np.ndarray  # bool: the held contract has a usable same-contract return that day
    ca_mask: np.ndarray  # bool: corporate-action day (returns zeroed)
    turnover: np.ndarray  # total futures turnover of the symbol that day (INR)
    lot: np.ndarray  # lot size of the held contract (NaN if unknown)
    held_exp: np.ndarray  # (T, S) int64 expiry ns of the held contract (0 if none)
    roll_after: np.ndarray  # (T, S) bool: a roll happens at this day's close
    ca_excluded: list[tuple[str, str, float, str]]  # (symbol, date, ratio, why)
    n_big_remaining: int
    n_returns: int
    n_missing_days: int


def build_continuous(panel: pd.DataFrame) -> ContinuousData:
    """Near-month series with roll 3 sessions before expiry; same-contract returns only."""
    panel = panel[(panel["close"] > 0) & (panel["open"] > 0)].copy()
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    sym_list = sorted(panel["symbol"].unique())
    sidx = {s: i for i, s in enumerate(sym_list)}
    didx = {d: i for i, d in enumerate(dates)}
    n_t, n_s = len(dates), len(sym_list)

    lot_map = _stable_lot(panel)
    panel = panel.assign(
        di=panel["date"].map(didx).astype(int), si=panel["symbol"].map(sidx).astype(int)
    )
    tot_turn = panel.groupby(["si", "di"])["turnover"].sum()
    turnover = np.zeros((n_t, n_s))
    turnover[tot_turn.index.get_level_values(1), tot_turn.index.get_level_values(0)] = (
        tot_turn.values
    )

    # expiry session index (last session on/before the expiry date)
    exps = np.sort(panel["expiry"].unique())
    exp_sess = {e: max(int(np.searchsorted(dates.values, e, side="right")) - 1, 0) for e in exps}
    panel["exp_i"] = panel["expiry"].map(exp_sess).astype(int)
    panel["roll_i"] = panel["exp_i"] - ROLL_SESSIONS_BEFORE_EXPIRY

    open_ = np.full((n_t, n_s), np.nan)
    close = np.full((n_t, n_s), np.nan)
    prev_close = np.full((n_t, n_s), np.nan)  # same-contract close on the previous held day
    lot = np.full((n_t, n_s), np.nan)
    held_exp = np.zeros((n_t, n_s), dtype="int64")
    roll_after = np.zeros((n_t, n_s), dtype=bool)

    # per (symbol, expiry): rows keyed by date index; held on day t when t <= roll_i (first such)
    for (si, exp), g in panel.groupby(["si", "expiry"], sort=False):
        g = g.sort_values("di")
        di = g["di"].to_numpy()
        roll_i = int(g["roll_i"].iloc[0])
        sel = di <= roll_i
        if not sel.any():
            continue
        # a contract is "the near" contract for days after the previous contract's roll; the
        # per-symbol resolution below picks the earliest expiry whose roll_i >= t
        g = g.assign(_exp=exp.value)
        for row in g.itertuples(index=False):
            t = row.di
            cur = held_exp[t, si]
            # earlier expiry wins (near-month) : only fill if empty or this expiry is nearer
            if row.roll_i >= t and (cur == 0 or exp.value < cur):
                held_exp[t, si] = exp.value
                open_[t, si] = row.open
                close[t, si] = row.close
                key = (row.symbol, row.date)
                lot[t, si] = lot_map.get(key, np.nan)
    # roll flags: held expiry changes from t to t+1
    changed = (held_exp[1:] != held_exp[:-1]) & (held_exp[1:] > 0) & (held_exp[:-1] > 0)
    roll_after[:-1] = changed

    # same-contract previous close: look up (symbol, expiry, previous session) directly
    close_lookup = panel.set_index(["si", "expiry", "di"])["close"]
    cl_dict = close_lookup.to_dict()
    exp_ts = {int(e.value): e for e in pd.to_datetime(exps)}
    for t in range(1, n_t):
        for si in np.nonzero(held_exp[t] > 0)[0]:
            e = exp_ts[int(held_exp[t, si])]
            prev_close[t, si] = cl_dict.get((si, e, t - 1), np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        r_cc_raw = close / prev_close - 1.0
        r_co = open_ / prev_close - 1.0
        r_oc = close / open_ - 1.0
    # corporate actions: same-contract |move| > 20% AND (lot-size change OR fractional ratio)
    excluded: list[tuple[str, str, float, str]] = []
    ca_mask = np.zeros((n_t, n_s), dtype=bool)
    ratio = 1.0 + r_cc_raw
    ratio_open = open_ / prev_close
    big = np.abs(r_cc_raw) > CA_MOVE_THRESHOLD
    big |= np.abs(r_co) > CA_MOVE_THRESHOLD  # gap at open on the ex-date
    lot_prev = np.full_like(lot, np.nan)
    lot_prev[1:] = pd.DataFrame(lot).ffill().to_numpy()[:-1]
    movers = (np.abs(r_cc_raw) > 0.10).sum(axis=1)  # names moving >10% per day
    for t, si in zip(*np.nonzero(big & np.isfinite(r_cc_raw)), strict=False):
        rr, ro = float(ratio[t, si]), float(ratio_open[t, si])
        lot_ok = lot_confirms(rr, lot[t, si], lot_prev[t, si]) or lot_confirms(
            ro, lot[t, si], lot_prev[t, si]
        )
        frac = (fraction_ratio(rr) or fraction_ratio(ro)) and movers[t] < MARKET_SHOCK_NAMES
        if lot_ok or frac:
            ca_mask[t, si] = True
            why = "lot+ratio" if lot_ok and frac else ("lot" if lot_ok else "ratio")
            excluded.append((sym_list[si], str(dates[t].date()), round(rr, 4), why))
    r_co = np.where(ca_mask, 0.0, r_co)
    r_oc = np.where(ca_mask, 0.0, r_oc)
    avail = np.isfinite(r_co) & np.isfinite(r_oc)
    n_missing = int(((held_exp > 0) & ~avail).sum())
    r_co = np.where(avail, r_co, 0.0)
    r_oc = np.where(avail, r_oc, 0.0)
    r_cc = (1.0 + r_co) * (1.0 + r_oc) - 1.0
    valid = avail & (held_exp > 0)
    big_rem = int((np.abs(r_cc[valid]) > CA_MOVE_THRESHOLD).sum())
    return ContinuousData(
        dates=dates,
        symbols=sym_list,
        open_=open_,
        close=close,
        r_co=r_co,
        r_oc=r_oc,
        r_cc=r_cc,
        prev_close=prev_close,
        avail=valid,
        ca_mask=ca_mask,
        turnover=turnover,
        lot=lot,
        held_exp=held_exp,
        roll_after=roll_after,
        ca_excluded=excluded,
        n_big_remaining=big_rem,
        n_returns=int(valid.sum()),
        n_missing_days=n_missing,
    )


# ------------------------------------------------------------------------------------ costs
@dataclass(frozen=True)
class FuturesCostModel:
    """NSE stock-futures charges per order; slippage is modelled separately (half spread)."""

    brokerage_per_order_inr: float = 20.0
    exchange_txn_pct: float = 0.000019  # ~0.0019%
    sebi_pct: float = 0.000001  # 0.0001%
    stamp_duty_buy_pct: float = 0.00002  # 0.002% on BUY turnover
    gst_pct: float = 0.18  # on brokerage + exchange + SEBI
    half_spread: float = 0.0004  # 0.04% per fill; 0.0008 at 2x stress


def futures_stt_rate(on: date | pd.Timestamp) -> float:
    """STT on the SELL side of futures: the schedule in the task brief (0.05% from 2026-04-01
    is the rate docs/strategy-review-intraday-2026-12-05.md already assumes)."""
    d = pd.Timestamp(on).date()
    if d >= date(2026, 4, 1):
        return 0.0005
    if d >= date(2024, 10, 1):
        return 0.0002
    return 0.0001


def futures_charges_inr(
    side: str, notionals: np.ndarray | float, on: date | pd.Timestamp, m: FuturesCostModel
) -> float:
    """Total charges of one order per nonzero element of ``notionals`` (all on ``side``)."""
    n = np.abs(np.atleast_1d(np.asarray(notionals, dtype=float)))
    n = n[n > 0]
    if n.size == 0:
        return 0.0
    turnover = float(n.sum())
    orders = n.size
    brokerage = m.brokerage_per_order_inr * orders
    exch = turnover * m.exchange_txn_pct
    sebi = turnover * m.sebi_pct
    stt = turnover * futures_stt_rate(on) if side == "SELL" else 0.0
    stamp = turnover * m.stamp_duty_buy_pct if side == "BUY" else 0.0
    return brokerage + stt + exch + sebi + stamp + (brokerage + exch + sebi) * m.gst_pct


@dataclass(frozen=True)
class CashCostModel:
    """Delivery equity: STT 0.1% each side, stamp 0.015% on buys, zero brokerage, DP ~INR 15 per
    scrip sold (+GST). Exchange/SEBI charges added for completeness (~0.0031% each side)."""

    stt_pct: float = 0.001
    stamp_buy_pct: float = 0.00015
    exchange_pct: float = 0.0000297
    sebi_pct: float = 0.000001
    dp_per_sell_inr: float = 15.0
    gst_pct: float = 0.18
    half_spread: float = 0.0004


def cash_charges_inr(side: str, notionals: np.ndarray | float, m: CashCostModel) -> float:
    n = np.abs(np.atleast_1d(np.asarray(notionals, dtype=float)))
    n = n[n > 0]
    if n.size == 0:
        return 0.0
    t = float(n.sum())
    dp = m.dp_per_sell_inr * n.size if side == "SELL" else 0.0
    exch, sebi = t * m.exchange_pct, t * m.sebi_pct
    stamp = t * m.stamp_buy_pct if side == "BUY" else 0.0
    return t * m.stt_pct + stamp + exch + sebi + dp + (dp + exch + sebi) * m.gst_pct


# ------------------------------------------------------------------------------ signals/ranks
def _shift(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def compute_signals(cd: ContinuousData) -> dict[str, np.ndarray]:
    """Score arrays (T, S); higher score = long side. Row t uses closes up to t only."""
    idx = np.cumprod(1.0 + cd.r_cc, axis=0)
    hist = np.cumsum(cd.held_exp > 0, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mom = _shift(idx, 21) / _shift(idx, 252) - 1.0
        rev5 = idx / _shift(idx, 5) - 1.0
        hi = pd.DataFrame(idx).rolling(252, min_periods=252).max().to_numpy()
        high52 = idx / hi
    ok = (hist >= MIN_HISTORY) & (cd.held_exp > 0)
    out = {"MOM_12_1": mom, "REV_5D": -rev5, "HIGH_52W": high52}
    return {k: np.where(ok & np.isfinite(v), v, np.nan) for k, v in out.items()}


def liquidity(cd: ContinuousData) -> np.ndarray:
    return pd.DataFrame(cd.turnover).rolling(20, min_periods=20).median().to_numpy()


def rebalance_signal_days(cd: ContinuousData, schedule: str) -> list[int]:
    """Session indices whose close is the signal; trade at the next session open."""
    n_t = len(cd.dates)
    if schedule == "monthly":
        exps = pd.to_datetime(np.unique(cd.held_exp[cd.held_exp > 0]))
        days = {
            max(int(np.searchsorted(cd.dates.values, e.to_datetime64(), side="right")) - 1, 0)
            for e in exps
        }
    elif schedule == "weekly":
        wk = cd.dates.isocalendar()
        key = (wk["year"].astype(int) * 100 + wk["week"].astype(int)).to_numpy()
        days = {i for i in range(n_t - 1) if key[i] != key[i + 1]}
    else:
        raise ValueError(schedule)
    return sorted(d for d in days if MIN_HISTORY <= d < n_t - 1)


def rank_baskets(
    cd: ContinuousData, score: np.ndarray, liq: np.ndarray, t: int, n_univ: int = UNIVERSE_SIZE
) -> tuple[list[int], list[int], list[int]]:
    """(long names best-first, short names worst-first, universe) at the close of session t."""
    sc = score[t]
    cand = np.nonzero(np.isfinite(sc) & np.isfinite(liq[t]))[0]
    if cand.size < 20:
        return [], [], []
    univ = cand[np.argsort(-liq[t, cand], kind="stable")[:n_univ]]
    order = univ[np.argsort(-sc[univ], kind="stable")]
    q = max(len(univ) // 5, 1)
    return list(order[:q]), list(order[::-1][:q]), list(univ)


def factor_targets(
    cd: ContinuousData,
    score: np.ndarray,
    liq: np.ndarray,
    schedule: str,
    variant: str,
    capital: float = FACTOR_CAPITAL_INR,
) -> dict[int, np.ndarray]:
    """Target *units* per symbol at the t+1 open. Variants (notional per leg = ``capital``):
    LS long top + short bottom quintile; LONG top quintile; LONG_MINUS_EW top quintile minus the
    equal-weight universe; EW the equal-weight universe (long)."""
    out: dict[int, np.ndarray] = {}
    for t in rebalance_signal_days(cd, schedule):
        lg, sh, univ = rank_baskets(cd, score, liq, t)
        if not lg:
            continue
        tn = np.zeros(len(cd.symbols))  # target notional
        if variant == "LS":
            tn[lg] += capital / len(lg)
            tn[sh] -= capital / len(sh)
        elif variant == "LONG":
            tn[lg] += capital / len(lg)
        elif variant == "LONG_MINUS_EW":
            tn[lg] += capital / len(lg)
            tn[univ] -= capital / len(univ)
        elif variant == "EW":
            tn[univ] += capital / len(univ)
        else:
            raise ValueError(variant)
        px = cd.open_[t + 1]
        units = np.where(np.isfinite(px) & (px > 0), tn / np.where(px > 0, px, 1.0), 0.0)
        out[t + 1] = units
    return out


def lot_targets(
    cd: ContinuousData,
    score: np.ndarray,
    liq: np.ndarray,
    schedule: str,
    capital: float,
    margin_pct: float = MARGIN_PCT,
    cap_pct: float = MARGIN_CAP_PCT,
    min_per_side: int = 2,
) -> tuple[dict[int, np.ndarray], dict[str, float]]:
    """Whole-lot long/short book: 1 lot per name, lighter side adds its next-best name that
    fits the margin cap, so long and short notional stay as balanced as lots allow. Flat when
    fewer than ``min_per_side`` names fit on a side. Returns (targets, stats)."""
    out: dict[int, np.ndarray] = {}
    npos, imbal, flat, n_reb = [], [], 0, 0
    budget = capital * cap_pct
    for t in rebalance_signal_days(cd, schedule):
        lg, sh, _ = rank_baskets(cd, score, liq, t)
        if not lg:
            continue
        n_reb += 1
        lot_val = cd.lot[t] * cd.close[t]  # contract value at the signal close
        sides = {
            1: [i for i in lg if np.isfinite(lot_val[i])],
            -1: [i for i in sh if np.isfinite(lot_val[i])],
        }
        ptr = {1: 0, -1: 0}
        notional = {1: 0.0, -1: 0.0}
        chosen: dict[int, list[int]] = {1: [], -1: []}
        used = 0.0
        while True:
            side = 1 if notional[1] <= notional[-1] else -1
            added = False
            lst = sides[side]
            while ptr[side] < len(lst):
                i = lst[ptr[side]]
                ptr[side] += 1
                if used + margin_pct * lot_val[i] <= budget:
                    chosen[side].append(i)
                    notional[side] += lot_val[i]
                    used += margin_pct * lot_val[i]
                    added = True
                    break
            if not added:
                break
        units = np.zeros(len(cd.symbols))
        if len(chosen[1]) >= min_per_side and len(chosen[-1]) >= min_per_side:
            for side in (1, -1):
                for i in chosen[side]:
                    units[i] = side * cd.lot[t, i]
            npos.append(len(chosen[1]) + len(chosen[-1]))
            tot = notional[1] + notional[-1]
            imbal.append(abs(notional[1] - notional[-1]) / tot)
        else:
            flat += 1
            npos.append(0)
        out[t + 1] = units
    stats = {
        "avg_positions": round(float(np.mean(npos)), 2) if npos else 0.0,
        "pct_rebalances_flat": round(100.0 * flat / max(n_reb, 1), 1),
        "avg_long_short_imbalance_pct": round(100 * float(np.mean(imbal)), 1) if imbal else 0.0,
    }
    return out, stats


# -------------------------------------------------------------------------------- simulation
@dataclass
class SimResult:
    dates: pd.DatetimeIndex
    gross: np.ndarray  # daily gross P&L (INR)
    cost_trade: np.ndarray
    cost_roll: np.ndarray
    traded: np.ndarray  # traded notional per day (INR)
    gross_exp: np.ndarray  # sum |notional| after the day's trades
    n_pos: np.ndarray
    forced_closes: int = 0

    @property
    def net(self) -> np.ndarray:
        return self.gross - self.cost_trade - self.cost_roll


def simulate(
    cd: ContinuousData,
    targets: dict[int, np.ndarray],
    product: str = "fut",
    half_spread: float | None = None,
    carry_pct: float = 0.0,
    fut_model: FuturesCostModel | None = None,
    cash_model: CashCostModel | None = None,
) -> SimResult:
    """Daily MTM simulation in units. Orders fill at the open of the target day (with half-
    spread slippage); P&L is built from same-contract returns, so roll gaps never enter.
    Futures roll costs a full round trip at the close; cash holdings never roll."""
    fm = fut_model or FuturesCostModel()
    cm = cash_model or CashCostModel()
    hs = (
        half_spread
        if half_spread is not None
        else (fm.half_spread if product == "fut" else cm.half_spread)
    )
    n_t, n_s = cd.open_.shape
    q = np.zeros(n_s)
    last_px = np.full(n_s, np.nan)
    gross = np.zeros(n_t)
    c_tr, c_roll, traded = np.zeros(n_t), np.zeros(n_t), np.zeros(n_t)
    gexp, npos = np.zeros(n_t), np.zeros(n_t)
    forced = 0
    for t in range(n_t):
        on = cd.dates[t]
        avail = cd.avail[t]
        # corporate action: contract value conserved, units rescale
        ca = cd.ca_mask[t] & avail & (q != 0)
        if ca.any():
            q[ca] *= cd.prev_close[t, ca] / cd.open_[t, ca]
        # overnight P&L on same-contract returns
        pc = np.where(avail, cd.prev_close[t], 0.0)
        gross[t] += float(np.sum(q * pc * np.where(avail, cd.r_co[t], 0.0)))
        # force-close positions that cannot be priced (contract left the data)
        dead = (q != 0) & ~avail & (cd.held_exp[t] == 0)
        if dead.any():
            forced += int(dead.sum())
            n = np.abs(q[dead] * np.nan_to_num(last_px[dead]))
            c_tr[t] += _trade_cost(product, "SELL", n / 2, on, hs, fm, cm) + _trade_cost(
                product, "BUY", n / 2, on, hs, fm, cm
            )
            q[dead] = 0.0
        if t in targets:
            tgt = np.where(avail, targets[t], 0.0)
            delta = tgt - q
            px = np.where(avail, cd.open_[t], 0.0)
            dn = delta * px
            buy, sell = dn[dn > 1.0], -dn[dn < -1.0]
            c_tr[t] += _trade_cost(product, "BUY", buy, on, hs, fm, cm)
            c_tr[t] += _trade_cost(product, "SELL", sell, on, hs, fm, cm)
            traded[t] = buy.sum() + sell.sum()
            q = np.where(np.abs(dn) > 1.0, tgt, q)
        op = np.where(avail, cd.open_[t], 0.0)
        gross[t] += float(np.sum(q * op * np.where(avail, cd.r_oc[t], 0.0)))
        cl = np.where(avail, cd.close[t], 0.0)
        last_px = np.where(avail, cd.close[t], last_px)
        notional = np.abs(q) * np.where(avail, cl, np.nan_to_num(last_px))
        gexp[t], npos[t] = float(notional.sum()), float((q != 0).sum())
        if carry_pct:
            gross[t] += float(np.sum(q * np.nan_to_num(last_px))) * carry_pct / 100.0 / TRADING_DAYS
        if product == "fut" and cd.roll_after[t].any():
            r = cd.roll_after[t] & (q != 0) & avail
            if r.any():
                n = np.abs(q[r] * cl[r])
                c_roll[t] += (
                    2.0 * hs * float(n.sum())
                    + futures_charges_inr("SELL", n, on, fm)
                    + futures_charges_inr("BUY", n, on, fm)
                )
                traded[t] += 2.0 * float(n.sum())
    return SimResult(cd.dates, gross, c_tr, c_roll, traded, gexp, npos, forced)


def _trade_cost(product, side, notionals, on, hs, fm, cm) -> float:
    n = np.atleast_1d(np.asarray(notionals, dtype=float))
    n = n[n > 0]
    if n.size == 0:
        return 0.0
    slip = hs * float(n.sum())
    if product == "fut":
        return slip + futures_charges_inr(side, n, on, fm)
    return slip + cash_charges_inr(side, n, cm)


# ----------------------------------------------------------------------------------- reports
def stats_for(
    res: SimResult, capital: float, start: str, end: str, net: np.ndarray | None = None
) -> dict[str, float]:
    from ai_automator.backtest.mcx_trend import summarize_equity

    s, e = pd.Timestamp(start), pd.Timestamp(end)
    m = (res.dates >= s) & (res.dates <= e)
    if not m.any():
        return {}
    pnl = (res.net if net is None else net)[m]
    dts = [d.date() for d in res.dates[m]]
    base = summarize_equity(dict(zip(dts, pnl, strict=True)), dts[0], dts[-1], capital)
    yrs = max((dts[-1] - dts[0]).days / 365.25, 1.0 / 12.0)
    sd = float(np.std(pnl))
    exp_days = res.gross_exp[m]
    avg_exp = float(exp_days[exp_days > 0].mean()) if (exp_days > 0).any() else 0.0
    base.update(
        sharpe=round(float(np.mean(pnl)) / sd * math.sqrt(TRADING_DAYS), 2) if sd > 0 else 0.0,
        turnover_x=round(float(res.traded[m].sum()) / yrs / avg_exp, 1) if avg_exp else 0.0,
        cost_drag_pct=round(
            float((res.cost_trade[m] + res.cost_roll[m]).sum()) / capital / yrs * 100, 2
        ),
        roll_cost_pct=round(float(res.cost_roll[m].sum()) / capital / yrs * 100, 2),
        gross_pct=round(float(res.gross[m].sum()) / capital / yrs * 100, 2),
        avg_positions=round(float(res.n_pos[m][exp_days > 0].mean()), 1) if avg_exp else 0.0,
    )
    return base


def _fmt(st: dict[str, float]) -> str:
    if not st:
        return "-"
    return f"{st['ann_simple_pct']:+.1f}% ({st['max_dd_pct']:.0f}%) S{st['sharpe']:+.2f}"


def nifty_spot() -> pd.Series:
    frames = []
    for ds in ("data/nse_bhavcopy/fo_daily_old.parquet", "data/nse_bhavcopy/fo_daily.parquet"):
        d = pd.read_parquet(ds, columns=["date", "symbol", "underlying"])
        frames.append(d[d["symbol"] == "NIFTY"].groupby("date")["underlying"].first())
    s = pd.concat(frames)
    s.index = pd.to_datetime(s.index)
    return s[~s.index.duplicated()].sort_index()


def nifty_buy_hold(capital: float, spot: pd.Series) -> SimResult:
    ret = spot.pct_change().fillna(0.0).to_numpy()
    n = len(spot)
    return SimResult(
        pd.DatetimeIndex(spot.index), ret * capital, np.zeros(n), np.zeros(n), np.zeros(n),
        np.full(n, capital), np.ones(n),
    )  # fmt: skip


def load_nse_daily(skip: bool) -> dict[date, float]:
    if skip:
        return {}
    if NSE_CACHE.exists():
        raw = json.loads(NSE_CACHE.read_text())
        return {date.fromisoformat(k): v for k, v in raw.items()}
    from ai_automator.backtest.mcx_trend import run_nse_live_book_equity

    daily = run_nse_live_book_equity()
    NSE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    NSE_CACHE.write_text(json.dumps({k.isoformat(): v for k, v in daily.items()}))
    return daily


def pnl_dict(res: SimResult, scale: float = 1.0) -> dict[date, float]:
    return {d.date(): float(v) * scale for d, v in zip(res.dates, res.net, strict=True)}


def full_report(skip_nse: bool = False) -> dict:
    panel = pd.read_parquet(PANEL)
    cd = build_continuous(panel)
    del panel
    sig = compute_signals(cd)
    liq = liquidity(cd)
    rep: dict = {}
    # data quality
    univ_sizes = {}
    for y in range(2011, 2027):
        t = int(np.searchsorted(cd.dates.values, np.datetime64(f"{y}-06-30")))
        t = min(t, len(cd.dates) - 1)
        univ_sizes[y] = {
            "stocks_with_futures": int((cd.held_exp[t] > 0).sum()),
            "eligible_universe": len(rank_baskets(cd, sig["MOM_12_1"], liq, t)[2]),
        }
    rep["data_quality"] = {
        "symbols": len(cd.symbols),
        "ca_excluded_days": len(cd.ca_excluded),
        "ca_excluded_by_evidence": pd.Series([w for *_, w in cd.ca_excluded])
        .value_counts()
        .to_dict(),
        "remaining_returns": cd.n_returns,
        "remaining_abs_gt20_count": cd.n_big_remaining,
        "remaining_abs_gt20_frac": cd.n_big_remaining / max(cd.n_returns, 1),
        "missing_contract_days": cd.n_missing_days,
        "universe_by_year": univ_sizes,
        "ca_excluded": cd.ca_excluded,
    }
    stressed = {"base": 0.0004, "2x": 0.0008}
    results: dict[str, SimResult] = {}
    table: dict = {}
    for strat in STRATEGIES:
        sched = SCHEDULE[strat]
        for var in ("LS", "LONG", "LONG_MINUS_EW", "EW"):
            tg = factor_targets(cd, sig[strat], liq, sched, var)
            for sl, hs in stressed.items():
                if sl == "2x" and var != "LS":
                    continue
                res = simulate(cd, tg, "fut", half_spread=hs)
                results[f"{strat}|{var}|{sl}"] = res
                table[f"{strat}|{var}|{sl}"] = {
                    lab: stats_for(res, FACTOR_CAPITAL_INR, a, b) for lab, a, b in PERIODS
                }
    rep["factor_level"] = table
    # dev selection: best net long-short return/DD with >=5 positive dev years
    scores = {}
    for strat in STRATEGIES:
        dev = table[f"{strat}|LS|base"]["2011-19"]
        scores[strat] = (
            dev["ann_simple_pct"] / max(dev["max_dd_pct"], 0.1) if dev["pos_years"] >= 5 else -1.0
        )
    best = max(STRATEGIES, key=lambda s: scores[s])
    rep["dev_scores"] = scores
    rep["dev_best"] = best

    # tradable whole-lot level
    lots: dict = {}
    for strat in STRATEGIES:
        for cap in (400_000.0, 1_000_000.0, 2_500_000.0):
            tg, st = lot_targets(cd, sig[strat], liq, SCHEDULE[strat], cap)
            for sl, hs in stressed.items():
                res = simulate(cd, tg, "fut", half_spread=hs)
                results[f"{strat}|LOTS{int(cap)}|{sl}"] = res
                lots[f"{strat}|{int(cap)}|{sl}"] = {
                    "lot_stats": st,
                    **{lab: stats_for(res, cap, a, b) for lab, a, b in PERIODS},
                }
    rep["lots"] = lots

    # cash-equity proxy: long leg of the dev-best factor, INR 4L, vs EW universe and NIFTY
    cash_cap = 400_000.0
    cash: dict = {}
    spot = nifty_spot()
    for name, var, strat in (("LONG_" + best, "LONG", best), ("EW_UNIVERSE", "EW", best)):
        tg = factor_targets(cd, sig[strat], liq, SCHEDULE[strat], var, capital=cash_cap)
        for sl, hs in stressed.items():
            r = simulate(cd, tg, "cash", half_spread=hs, carry_pct=CASH_CARRY_PCT)
            results[f"CASH|{name}|{sl}"] = r
            cash[f"{name}|{sl}"] = {lab: stats_for(r, cash_cap, a, b) for lab, a, b in PERIODS}
    nb = nifty_buy_hold(cash_cap, spot)
    cash["NIFTY_SPOT_PRICE"] = {lab: stats_for(nb, cash_cap, a, b) for lab, a, b in PERIODS}
    rep["cash_proxy"] = cash

    # combination with the live NSE book (best on dev only)
    if not skip_nse:
        from ai_automator.backtest.mcx_trend import (
            portfolio_correlation_stats,
            summarize_equity,
        )

        nse = load_nse_daily(False)
        comb: dict = {}
        corr: dict = {}
        sleeves = {
            "FACTOR_LS_scaled_to_4L": pnl_dict(
                results[f"{best}|LS|base"], 400_000.0 / FACTOR_CAPITAL_INR
            ),
            "FACTOR_LS_2x_scaled_to_4L": pnl_dict(
                results[f"{best}|LS|2x"], 400_000.0 / FACTOR_CAPITAL_INR
            ),
            "LOTS_10L": pnl_dict(results[f"{best}|LOTS1000000|base"]),
            "LOTS_25L": pnl_dict(results[f"{best}|LOTS2500000|base"]),
        }
        sleeve_cap = {
            "FACTOR_LS_scaled_to_4L": 4e5,
            "FACTOR_LS_2x_scaled_to_4L": 4e5,
            "LOTS_10L": 1e6,
            "LOTS_25L": 2.5e6,
        }
        for lab, a, b in PERIODS:
            s_d, e_d = date.fromisoformat(a), date.fromisoformat(b)
            comb[lab] = {"NSE_ONLY": summarize_equity(nse, s_d, e_d, 4e5)}
            corr[lab] = {}
            for name, sl in sleeves.items():
                both = {d: nse.get(d, 0.0) + sl.get(d, 0.0) for d in sorted(set(nse) | set(sl))}
                comb[lab][name] = summarize_equity(sl, s_d, e_d, sleeve_cap[name])
                comb[lab]["COMBINED_" + name] = summarize_equity(
                    both, s_d, e_d, 4e5 + sleeve_cap[name]
                )
                corr[lab][name] = portfolio_correlation_stats(nse, sl, s_d, e_d)
        rep["combination"] = comb
        rep["correlations"] = corr
    rep["nse_available"] = not skip_nse
    return rep


def print_tables(rep: dict) -> None:
    dq = rep["data_quality"]
    print(
        f"symbols={dq['symbols']} CA-excluded={dq['ca_excluded_days']} "
        f"{dq['ca_excluded_by_evidence']}"
    )
    print(
        f"remaining returns={dq['remaining_returns']} |r|>20%: {dq['remaining_abs_gt20_count']} "
        f"({dq['remaining_abs_gt20_frac']:.4%})"
    )
    print("universe:", dq["universe_by_year"])
    labs = [p[0] for p in PERIODS]
    print("\nFACTOR LEVEL (simple %/yr (maxDD%) Sharpe)\n", " | ".join(["variant", *labs]))
    for k, v in rep["factor_level"].items():
        print(k, " | ".join(_fmt(v[lb]) for lb in labs))
    print("\nWHOLE LOTS\n")
    for k, v in rep["lots"].items():
        print(k, v["lot_stats"], " | ".join(_fmt(v[lb]) for lb in labs))
    print("\nCASH PROXY\n")
    for k, v in rep["cash_proxy"].items():
        print(k, " | ".join(_fmt(v[lb]) for lb in labs))
    print("dev scores", rep["dev_scores"], "best", rep["dev_best"])
    if rep.get("nse_available"):
        print("\nCOMBINATION")
        for lab in labs:
            for k, v in rep["combination"][lab].items():
                print(lab, k, _fmt(v) if "sharpe" in v else v)
            print(lab, "corr", rep["correlations"][lab])


def main() -> None:
    ap = argparse.ArgumentParser(description="NSE stock-futures factor research")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-panel")
    rp = sub.add_parser("report")
    rp.add_argument("--skip-nse", action="store_true", help="skip the NSE live-book combination")
    args = ap.parse_args()
    if args.cmd == "build-panel":
        print(f"rows: {build_panel()}", flush=True)
    else:
        rep = full_report(skip_nse=args.skip_nse)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "report.json").write_text(json.dumps(rep, indent=2, default=str))
        print_tables(rep)


if __name__ == "__main__":
    main()
