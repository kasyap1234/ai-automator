"""MCX Mini/Micro daily trend-following backtest & NSE combined portfolio analysis.

Research module (see docs/strategy-review-mcx-2026-12-05.md):
- Downloads global futures (CL=F, NG=F, GC=F, SI=F, INR=X) via yfinance, plus real Upstox
  2026 MCX futures and 2010-2026 GOLDBEES daily history for proxy calibration & verification.
- Simulates zero-lookahead daily trend-following on INR 4L capital (pure trading returns,
  excluding pledge yield) with realistic MCX statutory charges, slippage, and monthly rollovers.
- Combines the dev-selected MCX strategy's daily MTM series with the live NSE playbook
  (SWING_CREDIT + FAR_STRANGLE) on unified margin.

Usage::

    uv run --with yfinance python -m ai_automator.backtest.mcx_trend --fetch
    uv run python -m ai_automator.backtest.mcx_trend --report
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import pandas as pd

from ai_automator.backtest.ohlc_straddle import PERIODS

RESEARCH_DIR = Path("data/mcx_research")
GLOBAL_PARQUET = RESEARCH_DIR / "global_futures_raw.parquet"
UPSTOX_MCX_PARQUET = RESEARCH_DIR / "upstox_mcx_2026.parquet"
UPSTOX_GOLDBEES_PARQUET = RESEARCH_DIR / "upstox_goldbees_2010_2026.parquet"
CALIBRATION_JSON = RESEARCH_DIR / "calibration.json"

CAPITAL_INR = 400_000.0
TROY_OZ_TO_GRAMS = 31.1034768
TRADING_DAYS_PER_YEAR = 252.0
RISK_PER_TRADE_PCT = 0.02
ONE_LOT_MAX_RISK_PCT = 0.035
MAX_MCX_MARGIN_PCT = 0.45

Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class MCXContractSpec:
    symbol: str
    yf_ticker: str
    multiplier: float
    margin_pct: float
    rolls_per_yr: int
    roll_months: frozenset[int]
    unit_scale: float  # price conversion from USD/unit to INR/quote_unit (before FX & duty)
    upstox_asset: str


ALL_MONTHS = frozenset(range(1, 13))
EVEN_MONTHS = frozenset({2, 4, 6, 8, 10, 12})
SILVER_ROLL_MONTHS = frozenset({2, 4, 6, 8, 11})

CONTRACTS: dict[str, MCXContractSpec] = {
    "CRUDEOILM": MCXContractSpec(
        symbol="CRUDEOILM",
        yf_ticker="CL=F",
        multiplier=10.0,
        margin_pct=0.32,
        rolls_per_yr=12,
        roll_months=ALL_MONTHS,
        unit_scale=1.0,
        upstox_asset="CRUDEOILM",
    ),
    "NATGASMINI": MCXContractSpec(
        symbol="NATGASMINI",
        yf_ticker="NG=F",
        multiplier=250.0,
        margin_pct=0.25,
        rolls_per_yr=12,
        roll_months=ALL_MONTHS,
        unit_scale=1.0,
        upstox_asset="NATGASMINI",
    ),
    "GOLDTEN": MCXContractSpec(
        symbol="GOLDTEN",
        yf_ticker="GC=F",
        multiplier=1.0,  # quote is INR per 10g; 10g contract => 1.0x quote
        margin_pct=0.13,
        rolls_per_yr=6,
        roll_months=EVEN_MONTHS,
        unit_scale=10.0 / TROY_OZ_TO_GRAMS,
        upstox_asset="GOLDTEN",
    ),
    "SILVERMIC": MCXContractSpec(
        symbol="SILVERMIC",
        yf_ticker="SI=F",
        multiplier=1.0,  # quote is INR per 1kg; 1kg contract => 1.0x quote
        margin_pct=0.16,
        rolls_per_yr=5,
        roll_months=SILVER_ROLL_MONTHS,
        unit_scale=1000.0 / TROY_OZ_TO_GRAMS,
        upstox_asset="SILVERMIC",
    ),
}


@dataclass(frozen=True)
class MCXCostModel:
    brokerage_per_order_inr: float = 20.0
    ctt_sell_pct: float = 0.0001  # 0.01% on SELL turnover
    exchange_txn_pct: float = 0.000021  # 0.0021% both sides
    sebi_pct: float = 0.000001  # 0.0001% both sides
    stamp_duty_buy_pct: float = 0.00002  # 0.002% on BUY turnover
    gst_pct: float = 0.18
    half_spread_bps: float = 5.0  # 0.05% normal open fill slip
    stop_slip_bps: float = 15.0  # 0.15% stop fill slip


def compute_mcx_leg_charges_inr(
    side: Side,
    price: float,
    qty: float,
    model: MCXCostModel | None = None,
) -> float:
    """Statutory MCX futures charges + flat Rs 20 brokerage for one fill."""
    if qty <= 0 or price <= 0:
        return 0.0
    cfg = model or MCXCostModel()
    turnover = price * qty
    brokerage = cfg.brokerage_per_order_inr
    ctt = turnover * cfg.ctt_sell_pct if side == "SELL" else 0.0
    exch = turnover * cfg.exchange_txn_pct
    sebi = turnover * cfg.sebi_pct
    stamp = turnover * cfg.stamp_duty_buy_pct if side == "BUY" else 0.0
    gst = (brokerage + exch + sebi) * cfg.gst_pct
    return round(brokerage + ctt + exch + sebi + stamp + gst, 2)


def _load_env_token() -> str:
    env_path = Path(".env")
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return os.environ.get("UPSTOX_ACCESS_TOKEN", "")


def _download_yfinance(start: str = "2010-01-01", end: str = "2026-12-06") -> pd.DataFrame:
    import yfinance as yf  # optional research-only dep (`uv run --with yfinance`)

    tickers = ["CL=F", "NG=F", "GC=F", "SI=F", "INR=X"]
    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        df = yf.download(
            ticker, start=start, end=end, interval="1d", progress=False, auto_adjust=False
        )
        if df.empty:
            raise RuntimeError(f"yfinance returned empty data for {ticker}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df["Date"] = pd.to_datetime(df["Date"]).dt.date
        df = df.rename(
            columns={
                "Date": "date",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )[["date", "open", "high", "low", "close", "volume"]]
        df["ticker"] = ticker
        frames.append(df)
    out = (
        pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    )
    return out


def _fetch_upstox_calibration(token: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not token:
        raise RuntimeError("UPSTOX_ACCESS_TOKEN missing in environment / .env")
    hdr = {"Authorization": f"Bearer {token}", "Accept": "application/json"}

    # 1. Nearest liquid MCX contracts in 2026
    r_inst = httpx.get(
        "https://assets.upstox.com/market-quote/instruments/exchange/MCX.json.gz", timeout=30.0
    )
    r_inst.raise_for_status()
    mcx_inst = json.loads(gzip.decompress(r_inst.content))
    mcx_rows: list[dict] = []
    for sym, spec in CONTRACTS.items():
        cands = sorted(
            [
                x
                for x in mcx_inst
                if x.get("instrument_type") == "FUT" and x.get("asset_symbol") == spec.upstox_asset
            ],
            key=lambda x: x["expiry"],
        )
        if not cands:
            continue
        # Pick the contract with highest candle count / most liquid front-month
        best_candles: list = []
        best_sym = cands[0]["trading_symbol"]
        for c in cands[:2]:
            rc = httpx.get(
                f"https://api.upstox.com/v2/historical-candle/{c['instrument_key']}/day/2026-12-05/2025-01-01",
                headers=hdr,
                timeout=20.0,
            )
            cs = rc.json().get("data", {}).get("candles", [])
            if len(cs) > len(best_candles):
                best_candles = cs
                best_sym = c["trading_symbol"]
        for row in best_candles:
            mcx_rows.append(
                {
                    "symbol": sym,
                    "trading_symbol": best_sym,
                    "date": date.fromisoformat(row[0][:10]),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                    "oi": float(row[6]),
                }
            )
    mcx_df = pd.DataFrame(mcx_rows).sort_values(["symbol", "date"]).reset_index(drop=True)

    # 2. GOLDBEES 2010-2026 daily candles
    gb_rows: list[dict] = []
    ik = "NSE_EQ|INF204KB17I5"
    for y in range(2010, 2027):
        end_str = f"{y}-12-31" if y < 2026 else "2026-12-05"
        rg = httpx.get(
            f"https://api.upstox.com/v3/historical-candle/{ik}/days/1/{end_str}/{y}-01-01",
            headers=hdr,
            timeout=20.0,
        )
        rg.raise_for_status()
        for row in rg.json().get("data", {}).get("candles", []):
            gb_rows.append(
                {
                    "date": date.fromisoformat(row[0][:10]),
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                }
            )
    gb_df = (
        pd.DataFrame(gb_rows)
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    return mcx_df, gb_df


def calibrate_proxies(
    global_df: pd.DataFrame,
    upstox_mcx_df: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Measure median basis factor & daily return correlation vs real 2026 Upstox MCX futures."""
    fx = (
        global_df[global_df["ticker"] == "INR=X"][["date", "close"]]
        .rename(columns={"close": "fx"})
        .sort_values("date")
    )
    cal: dict[str, dict[str, float]] = {}
    for sym, spec in CONTRACTS.items():
        g = global_df[global_df["ticker"] == spec.yf_ticker].sort_values("date").copy()
        merged = pd.merge_asof(
            g.assign(dt=pd.to_datetime(g["date"])),
            fx.assign(dt=pd.to_datetime(fx["date"])).drop(columns=["date"]),
            on="dt",
            direction="backward",
        ).dropna(subset=["fx"])
        merged["raw_inr"] = merged["close"] * spec.unit_scale * merged["fx"]
        u = upstox_mcx_df[upstox_mcx_df["symbol"] == sym][["date", "close"]].rename(
            columns={"close": "u_close"}
        )
        ov = merged.merge(u, on="date", how="inner").sort_values("date")
        if ov.empty:
            cal[sym] = {"duty_factor": 1.0, "corr_daily_ret": float("nan"), "overlap_days": 0}
            continue
        ratios = ov["u_close"] / ov["raw_inr"]
        median_ratio = float(ratios.median())
        r_proxy = ov["raw_inr"].pct_change().dropna()
        r_upstox = ov["u_close"].pct_change().dropna()
        corr = float(r_proxy.corr(r_upstox))
        # Use calibrated duty factor for Gold and Silver (customs duty + MCX local premium);
        # keep 1.0 for Crude/NatGas unless materially off, still recording median ratio.
        duty = median_ratio if sym in ("GOLDTEN", "SILVERMIC") else 1.0
        cal[sym] = {
            "duty_factor": round(duty, 6),
            "median_ratio": round(median_ratio, 6),
            "ratio_iqr_low": round(float(ratios.quantile(0.25)), 6),
            "ratio_iqr_high": round(float(ratios.quantile(0.75)), 6),
            "corr_daily_ret": round(corr, 4),
            "overlap_days": int(len(ov)),
        }
    return cal


def fetch_data() -> dict[str, dict[str, float]]:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    token = _load_env_token()
    global_df = _download_yfinance()
    upstox_mcx_df, gb_df = _fetch_upstox_calibration(token)
    global_df.to_parquet(GLOBAL_PARQUET, index=False)
    upstox_mcx_df.to_parquet(UPSTOX_MCX_PARQUET, index=False)
    gb_df.to_parquet(UPSTOX_GOLDBEES_PARQUET, index=False)
    cal = calibrate_proxies(global_df, upstox_mcx_df)
    CALIBRATION_JSON.write_text(json.dumps(cal, indent=2))
    return cal


def load_mcx_bars(
    duty_factors: dict[str, float] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build INR-converted daily OHLC bars per MCX symbol from cached parquet files."""
    if not GLOBAL_PARQUET.exists():
        raise FileNotFoundError(f"Missing {GLOBAL_PARQUET}; run with --fetch first.")
    global_df = pd.read_parquet(GLOBAL_PARQUET)
    if duty_factors is None and CALIBRATION_JSON.exists():
        cal = json.loads(CALIBRATION_JSON.read_text())
        duty_factors = {k: float(v.get("duty_factor", 1.0)) for k, v in cal.items()}
    duty_factors = duty_factors or {}

    fx = (
        global_df[global_df["ticker"] == "INR=X"][["date", "close"]]
        .rename(columns={"close": "fx"})
        .sort_values("date")
    )
    fx["dt"] = pd.to_datetime(fx["date"])
    bars: dict[str, pd.DataFrame] = {}
    for sym, spec in CONTRACTS.items():
        g = global_df[global_df["ticker"] == spec.yf_ticker].sort_values("date").copy()
        g["dt"] = pd.to_datetime(g["date"])
        merged = pd.merge_asof(g, fx[["dt", "fx"]], on="dt", direction="backward").dropna(
            subset=["fx"]
        )
        scale = spec.unit_scale * duty_factors.get(sym, 1.0) * merged["fx"]
        df = pd.DataFrame(
            {
                "date": merged["date"].values,
                "open": (merged["open"] * scale).values,
                "high": (merged["high"] * scale).values,
                "low": (merged["low"] * scale).values,
                "close": (merged["close"] * scale).values,
                "volume": merged["volume"].values,
                "raw_close": merged["close"].values,
            }
        )
        # Drop duplicate dates if any, keep sorted
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        bars[sym] = df
    return bars


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute zero-lookahead daily indicators on a single contract DataFrame."""
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    prev_close = close.shift(1)

    # Guard ATR against <=0 prices (e.g. WTI 2020-04-20 negative print)
    # while keeping raw OHLC intact for actual fills/MTM.
    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # Ignore impossible negative-price spike in ATR smoothing so sizing doesn't freeze permanently,
    # or let positive days dominate via Wilder EMA:
    safe_tr = tr.where((close > 0) & (prev_close > 0), np.nan)
    out["atr14"] = safe_tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().ffill()

    # Donchian prior-N channels (strictly previous N bars: shift(1))
    out["hh20"] = high.rolling(20, min_periods=20).max().shift(1)
    out["ll20"] = low.rolling(20, min_periods=20).min().shift(1)
    out["hh10"] = high.rolling(10, min_periods=10).max().shift(1)
    out["ll10"] = low.rolling(10, min_periods=10).min().shift(1)
    out["hh55"] = high.rolling(55, min_periods=55).max().shift(1)
    out["ll55"] = low.rolling(55, min_periods=55).min().shift(1)

    # EMAs
    out["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    out["ema60"] = close.ewm(span=60, adjust=False, min_periods=60).mean()

    # TSMOM signals & realized 20d vol (on positive closes)
    pos_close = close.where(close > 0)
    ret = pos_close.pct_change(fill_method=None)
    out["vol20"] = ret.rolling(20, min_periods=20).std()
    out["ret60"] = pos_close / pos_close.shift(60) - 1.0
    out["ret120"] = pos_close / pos_close.shift(120) - 1.0
    return out


@dataclass
class MCXTrade:
    symbol: str
    strategy: str
    direction: int  # +1 long, -1 short
    entry_date: date
    exit_date: date | None
    lots: int
    entry_price: float
    exit_price: float
    gross_pnl_inr: float
    charges_inr: float
    roll_costs_inr: float
    exit_reason: str

    @property
    def net_pnl_inr(self) -> float:
        return self.gross_pnl_inr - self.charges_inr - self.roll_costs_inr


@dataclass
class _OpenPos:
    symbol: str
    direction: int
    lots: int
    entry_date: date
    entry_price: float
    stop_price: float | None
    best_close: float
    entry_charges: float
    roll_costs: float = 0.0
    last_close: float = 0.0


@dataclass
class MCXBacktestResult:
    strategy: str
    trades: list[MCXTrade]
    daily_mtm_pnl: dict[date, float]  # daily change in net equity (INR)
    equity_curve: dict[date, float]  # cumulative net P&L (INR)
    capital_inr: float = CAPITAL_INR
    skipped_margin: int = 0
    skipped_risk: int = 0
    aprils_2020_events: list[str] = field(default_factory=list)


STRATEGIES = (
    "DONCHIAN_20_10",
    "DONCHIAN_55_20",
    "EMA_20_60",
    "TSMOM_60",
    "TSMOM_120",
)


def _apply_slip(price: float, side: Side, bps: float) -> float:
    mult = 1.0 + (bps / 10_000.0) if side == "BUY" else 1.0 - (bps / 10_000.0)
    return price * mult


def _is_month_end_idx(dates: list[date], idx: int) -> bool:
    if idx >= len(dates) - 1:
        return False
    return dates[idx].month != dates[idx + 1].month


def run_mcx_strategy(
    bars_by_sym: dict[str, pd.DataFrame],
    strategy: str,
    specs: dict[str, MCXContractSpec] | None = None,
    cost_model: MCXCostModel | None = None,
    capital_inr: float = CAPITAL_INR,
    margin_cap_pct: float = MAX_MCX_MARGIN_PCT,
    max_day_jump_cap: float | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> MCXBacktestResult:
    """Zero-lookahead daily MCX portfolio backtest on shared INR 4L capital."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    specs = specs or CONTRACTS
    cm = cost_model or MCXCostModel()

    ind_by_sym: dict[str, pd.DataFrame] = {}
    all_dates_set: set[date] = set()
    for sym, df in bars_by_sym.items():
        ind = compute_indicators(df)
        if start_date is not None:
            ind = ind[ind["date"] >= start_date]
        if end_date is not None:
            ind = ind[ind["date"] <= end_date]
        ind = ind.reset_index(drop=True)
        if max_day_jump_cap is not None and not ind.empty:
            # Roll-gap sensitivity mode: cap synthetic continuous-splice overnight jumps
            ind = _cap_extreme_jumps(ind, max_day_jump_cap)
        ind_by_sym[sym] = ind
        all_dates_set.update(ind["date"].tolist())

    all_dates = sorted(all_dates_set)
    # Build fast lookup: (sym, date) -> row dict, plus sorted dates per sym for month-end check
    row_map: dict[str, dict[date, dict]] = {}
    sym_month_ends: dict[str, set[date]] = {}
    for sym, ind in ind_by_sym.items():
        records = ind.to_dict("records")
        row_map[sym] = {r["date"]: r for r in records}
        dlist = [r["date"] for r in records]
        sym_month_ends[sym] = {
            dlist[i] for i in range(len(dlist) - 1) if _is_month_end_idx(dlist, i)
        }

    open_pos: dict[str, _OpenPos] = {}
    # Pending orders generated on day t close, to execute at next available day open
    # Each item: {"action": "EXIT"|"ENTER", "direction": int, "stop_dist": float|None, "lots": int}
    pending: dict[str, list[dict]] = {sym: [] for sym in ind_by_sym}

    trades: list[MCXTrade] = []
    daily_mtm_pnl: dict[date, float] = {}
    equity_curve: dict[date, float] = {}
    realized_total = 0.0
    prev_equity = 0.0
    skipped_margin = 0
    skipped_risk = 0
    april_events: list[str] = []

    atr_mult = 2.5 if strategy == "DONCHIAN_20_10" else 3.0

    for d_idx, day in enumerate(all_dates):
        prev_day = all_dates[d_idx - 1] if d_idx > 0 else None

        # 1. Rollover charge check at open of first trading day of a roll month
        for sym, pos in list(open_pos.items()):
            r = row_map[sym].get(day)
            if r is None:
                continue
            spec = specs[sym]
            is_new_month = prev_day is None or (day.year, day.month) != (
                prev_day.year,
                prev_day.month,
            )
            if is_new_month and day.month in spec.roll_months and pos.entry_date < day:
                px = float(r["open"])
                if px > 0:
                    qty = pos.lots * spec.multiplier
                    exit_ch = compute_mcx_leg_charges_inr(
                        "SELL" if pos.direction > 0 else "BUY", px, qty, cm
                    )
                    ent_ch = compute_mcx_leg_charges_inr(
                        "BUY" if pos.direction > 0 else "SELL", px, qty, cm
                    )
                    slip_inr = 2.0 * (cm.half_spread_bps / 10_000.0) * px * qty
                    roll_cost = round(exit_ch + ent_ch + slip_inr, 2)
                    pos.roll_costs += roll_cost
                    realized_total -= roll_cost

        # 2. Execute pending orders at today's OPEN (generated on previous trading day's close)
        for sym in sorted(ind_by_sym):
            r = row_map[sym].get(day)
            if r is None or not pending[sym]:
                continue
            orders = pending[sym]
            pending[sym] = []
            spec = specs[sym]
            raw_open = float(r["open"])

            for order in orders:
                if order["action"] == "EXIT" and sym in open_pos:
                    pos = open_pos.pop(sym)
                    exit_side: Side = "SELL" if pos.direction > 0 else "BUY"
                    fill_px = (
                        _apply_slip(raw_open, exit_side, cm.half_spread_bps)
                        if raw_open > 0
                        else raw_open
                    )
                    qty = pos.lots * spec.multiplier
                    exit_ch = compute_mcx_leg_charges_inr(exit_side, max(fill_px, 0.01), qty, cm)
                    gross = pos.direction * (fill_px - pos.entry_price) * qty
                    realized_total += gross - exit_ch
                    trades.append(
                        MCXTrade(
                            symbol=sym,
                            strategy=strategy,
                            direction=pos.direction,
                            entry_date=pos.entry_date,
                            exit_date=day,
                            lots=pos.lots,
                            entry_price=round(pos.entry_price, 4),
                            exit_price=round(fill_px, 4),
                            gross_pnl_inr=round(gross, 2),
                            charges_inr=round(pos.entry_charges + exit_ch, 2),
                            roll_costs_inr=round(pos.roll_costs, 2),
                            exit_reason=order.get("reason", "SIGNAL_EXIT"),
                        )
                    )
                elif order["action"] == "ENTER" and sym not in open_pos:
                    if raw_open <= 0:
                        skipped_risk += 1
                        continue
                    direction = int(order["direction"])
                    lots = int(order["lots"])
                    if lots <= 0:
                        continue
                    # Enforce portfolio 45% MCX margin cap
                    used_margin = sum(
                        p.lots * specs[s].multiplier * max(p.last_close, 0.0) * specs[s].margin_pct
                        for s, p in open_pos.items()
                    )
                    lot_margin = raw_open * spec.multiplier * spec.margin_pct
                    avail_margin = capital_inr * margin_cap_pct - used_margin
                    max_lots_margin = (
                        int(math.floor(avail_margin / lot_margin)) if lot_margin > 0 else 0
                    )
                    lots = min(lots, max_lots_margin)
                    if lots <= 0:
                        skipped_margin += 1
                        continue
                    ent_side: Side = "BUY" if direction > 0 else "SELL"
                    fill_px = _apply_slip(raw_open, ent_side, cm.half_spread_bps)
                    qty = lots * spec.multiplier
                    ent_ch = compute_mcx_leg_charges_inr(ent_side, fill_px, qty, cm)
                    realized_total -= ent_ch
                    stop_dist = order.get("stop_dist")
                    stop_px = (
                        (fill_px - direction * float(stop_dist)) if stop_dist is not None else None
                    )
                    open_pos[sym] = _OpenPos(
                        symbol=sym,
                        direction=direction,
                        lots=lots,
                        entry_date=day,
                        entry_price=fill_px,
                        stop_price=stop_px,
                        best_close=fill_px,
                        entry_charges=ent_ch,
                        last_close=float(r["close"]) if float(r["close"]) > 0 else fill_px,
                    )

        # 3. Intraday stop check (gap-aware) and April 2020 logging
        for sym, pos in list(open_pos.items()):
            r = row_map[sym].get(day)
            if r is None:
                continue
            spec = specs[sym]
            o_px = float(r["open"])
            h_px = float(r["high"])
            l_px = float(r["low"])
            c_px = float(r["close"])
            if sym == "CRUDEOILM" and date(2020, 4, 15) <= day <= date(2020, 4, 25):
                april_events.append(
                    f"{day.isoformat()} CRUDEOILM dir={pos.direction} lots={pos.lots} "
                    f"O={o_px:.1f} H={h_px:.1f} L={l_px:.1f} C={c_px:.1f} stop={pos.stop_price}"
                )
            if pos.stop_price is not None:
                hit = (pos.direction > 0 and l_px <= pos.stop_price) or (
                    pos.direction < 0 and h_px >= pos.stop_price
                )
                if hit:
                    open_pos.pop(sym)
                    exit_side = "SELL" if pos.direction > 0 else "BUY"
                    # Gap-through-stop fills at open +- stop_slip; touch fills at stop +- stop_slip
                    if (pos.direction > 0 and o_px <= pos.stop_price) or (
                        pos.direction < 0 and o_px >= pos.stop_price
                    ):
                        raw_exit = o_px
                        reason = "GAP_STOP"
                    else:
                        raw_exit = pos.stop_price
                        reason = "ATR_STOP"
                    fill_px = (
                        _apply_slip(raw_exit, exit_side, cm.stop_slip_bps)
                        if raw_exit > 0
                        else raw_exit
                    )
                    qty = pos.lots * spec.multiplier
                    exit_ch = compute_mcx_leg_charges_inr(exit_side, max(fill_px, 0.01), qty, cm)
                    gross = pos.direction * (fill_px - pos.entry_price) * qty
                    realized_total += gross - exit_ch
                    trades.append(
                        MCXTrade(
                            symbol=sym,
                            strategy=strategy,
                            direction=pos.direction,
                            entry_date=pos.entry_date,
                            exit_date=day,
                            lots=pos.lots,
                            entry_price=round(pos.entry_price, 4),
                            exit_price=round(fill_px, 4),
                            gross_pnl_inr=round(gross, 2),
                            charges_inr=round(pos.entry_charges + exit_ch, 2),
                            roll_costs_inr=round(pos.roll_costs, 2),
                            exit_reason=reason,
                        )
                    )
                    continue

            # Update trailing stop on close for remaining open positions
            pos.last_close = c_px
            atr = r.get("atr14")
            if (
                pos.stop_price is not None
                and atr is not None
                and not pd.isna(atr)
                and atr > 0
                and c_px > 0
            ):
                if pos.direction > 0:
                    pos.best_close = max(pos.best_close, c_px)
                    pos.stop_price = max(pos.stop_price, pos.best_close - atr_mult * float(atr))
                else:
                    pos.best_close = min(pos.best_close, c_px)
                    pos.stop_price = min(pos.stop_price, pos.best_close + atr_mult * float(atr))

        # 4. Daily close MTM
        open_mtm = 0.0
        for sym, pos in open_pos.items():
            spec = specs[sym]
            r = row_map[sym].get(day)
            mark = float(r["close"]) if r is not None else pos.last_close
            open_mtm += pos.direction * (mark - pos.entry_price) * pos.lots * spec.multiplier
        cur_equity = realized_total + open_mtm
        daily_mtm_pnl[day] = cur_equity - prev_equity
        equity_curve[day] = cur_equity
        prev_equity = cur_equity

        # 5. Generate signals at day t close -> queued in `pending` for t+1 open
        for sym, spec in specs.items():
            r = row_map[sym].get(day)
            if r is None:
                continue
            c_px = float(r["close"])
            if c_px <= 0:
                # Never enter on negative/zero price; if open, flatten next open
                if sym in open_pos:
                    pending[sym].append({"action": "EXIT", "reason": "BAD_PRICE"})
                continue

            if strategy in ("DONCHIAN_20_10", "DONCHIAN_55_20", "EMA_20_60"):
                atr = r.get("atr14")
                if atr is None or pd.isna(atr) or atr <= 0:
                    continue
                stop_dist = atr_mult * float(atr)
                want_dir = 0
                exit_sig = False
                if strategy == "DONCHIAN_20_10":
                    hh, ll, ex_h, ex_l = r.get("hh20"), r.get("ll20"), r.get("hh10"), r.get("ll10")
                    if any(v is None or pd.isna(v) for v in (hh, ll, ex_h, ex_l)):
                        continue
                    if c_px > float(hh):
                        want_dir = 1
                    elif c_px < float(ll):
                        want_dir = -1
                    if sym in open_pos:
                        d_cur = open_pos[sym].direction
                        if (d_cur > 0 and c_px < float(ex_l)) or (d_cur < 0 and c_px > float(ex_h)):
                            exit_sig = True
                elif strategy == "DONCHIAN_55_20":
                    hh, ll, ex_h, ex_l = r.get("hh55"), r.get("ll55"), r.get("hh20"), r.get("ll20")
                    if any(v is None or pd.isna(v) for v in (hh, ll, ex_h, ex_l)):
                        continue
                    if c_px > float(hh):
                        want_dir = 1
                    elif c_px < float(ll):
                        want_dir = -1
                    if sym in open_pos:
                        d_cur = open_pos[sym].direction
                        if (d_cur > 0 and c_px < float(ex_l)) or (d_cur < 0 and c_px > float(ex_h)):
                            exit_sig = True
                elif strategy == "EMA_20_60":
                    e20, e60 = r.get("ema20"), r.get("ema60")
                    if e20 is None or e60 is None or pd.isna(e20) or pd.isna(e60):
                        continue
                    want_dir = (
                        1 if float(e20) > float(e60) else (-1 if float(e20) < float(e60) else 0)
                    )
                    if sym in open_pos and want_dir != 0 and open_pos[sym].direction != want_dir:
                        exit_sig = True

                # Check exit / flip
                if sym in open_pos:
                    cur_dir = open_pos[sym].direction
                    if exit_sig or (want_dir != 0 and want_dir != cur_dir):
                        pending[sym].append({"action": "EXIT", "reason": "CHANNEL_EXIT"})
                        if want_dir != 0 and want_dir != cur_dir:
                            lots = _size_atr_lots(capital_inr, stop_dist, spec.multiplier)
                            if lots > 0:
                                pending[sym].append(
                                    {
                                        "action": "ENTER",
                                        "direction": want_dir,
                                        "stop_dist": stop_dist,
                                        "lots": lots,
                                    }
                                )
                            else:
                                skipped_risk += 1
                elif want_dir != 0:
                    lots = _size_atr_lots(capital_inr, stop_dist, spec.multiplier)
                    if lots > 0:
                        pending[sym].append(
                            {
                                "action": "ENTER",
                                "direction": want_dir,
                                "stop_dist": stop_dist,
                                "lots": lots,
                            }
                        )
                    else:
                        skipped_risk += 1

            elif strategy in ("TSMOM_60", "TSMOM_120"):
                if day not in sym_month_ends[sym]:
                    continue
                ret_col = "ret60" if strategy == "TSMOM_60" else "ret120"
                ret_val, vol20 = r.get(ret_col), r.get("vol20")
                if (
                    ret_val is None
                    or vol20 is None
                    or pd.isna(ret_val)
                    or pd.isna(vol20)
                    or vol20 <= 0
                ):
                    continue
                want_dir = 1 if float(ret_val) > 0 else (-1 if float(ret_val) < 0 else 0)
                if want_dir == 0:
                    continue
                lots = _size_vol_lots(capital_inr, c_px, float(vol20), spec.multiplier)
                if sym in open_pos:
                    if open_pos[sym].direction != want_dir:
                        pending[sym].append({"action": "EXIT", "reason": "REBALANCE"})
                        if lots > 0:
                            pending[sym].append(
                                {
                                    "action": "ENTER",
                                    "direction": want_dir,
                                    "stop_dist": None,
                                    "lots": lots,
                                }
                            )
                        else:
                            skipped_risk += 1
                else:
                    if lots > 0:
                        pending[sym].append(
                            {
                                "action": "ENTER",
                                "direction": want_dir,
                                "stop_dist": None,
                                "lots": lots,
                            }
                        )
                    else:
                        skipped_risk += 1

    # Mark open positions closed at end of test
    if all_dates and open_pos:
        last_day = all_dates[-1]
        for sym, pos in list(open_pos.items()):
            spec = specs[sym]
            r = row_map[sym].get(last_day)
            raw_c = float(r["close"]) if r is not None else pos.last_close
            exit_side = "SELL" if pos.direction > 0 else "BUY"
            fill_px = _apply_slip(raw_c, exit_side, cm.half_spread_bps) if raw_c > 0 else raw_c
            qty = pos.lots * spec.multiplier
            exit_ch = compute_mcx_leg_charges_inr(exit_side, max(fill_px, 0.01), qty, cm)
            gross = pos.direction * (fill_px - pos.entry_price) * qty
            trades.append(
                MCXTrade(
                    symbol=sym,
                    strategy=strategy,
                    direction=pos.direction,
                    entry_date=pos.entry_date,
                    exit_date=last_day,
                    lots=pos.lots,
                    entry_price=round(pos.entry_price, 4),
                    exit_price=round(fill_px, 4),
                    gross_pnl_inr=round(gross, 2),
                    charges_inr=round(pos.entry_charges + exit_ch, 2),
                    roll_costs_inr=round(pos.roll_costs, 2),
                    exit_reason="END_OF_TEST",
                )
            )

    return MCXBacktestResult(
        strategy=strategy,
        trades=trades,
        daily_mtm_pnl=daily_mtm_pnl,
        equity_curve=equity_curve,
        capital_inr=capital_inr,
        skipped_margin=skipped_margin,
        skipped_risk=skipped_risk,
        aprils_2020_events=april_events,
    )


def _size_atr_lots(capital_inr: float, stop_dist: float, multiplier: float) -> int:
    one_lot_risk = stop_dist * multiplier
    if one_lot_risk <= 0:
        return 0
    lots = int(math.floor((capital_inr * RISK_PER_TRADE_PCT) / one_lot_risk))
    if lots == 0 and one_lot_risk <= capital_inr * ONE_LOT_MAX_RISK_PCT:
        lots = 1
    return lots


def _size_vol_lots(
    capital_inr: float,
    price: float,
    daily_vol: float,
    multiplier: float,
    target_ann_vol: float = 0.10,
) -> int:
    if price <= 0 or daily_vol <= 0 or multiplier <= 0:
        return 0
    target_daily_inr = (target_ann_vol / math.sqrt(TRADING_DAYS_PER_YEAR)) * capital_inr
    one_lot_daily_vol_inr = price * multiplier * daily_vol
    lots = int(math.floor(target_daily_inr / one_lot_daily_vol_inr))
    if lots == 0 and one_lot_daily_vol_inr <= 1.75 * target_daily_inr:
        lots = 1
    return lots


def _cap_extreme_jumps(ind: pd.DataFrame, max_jump: float) -> pd.DataFrame:
    """Sensitivity helper: adjust synthetic continuous-contract overnight roll jumps > max_jump."""
    df = ind.copy()
    o = df["open"].to_numpy(dtype=float).copy()
    h = df["high"].to_numpy(dtype=float).copy()
    lo = df["low"].to_numpy(dtype=float).copy()
    c = df["close"].to_numpy(dtype=float).copy()
    # Adjust cumulative shift so intraday bars stay valid while jump > max_jump is capped
    cum_offset = 0.0
    for i in range(1, len(df)):
        prev_c = c[i - 1]
        cur_o = o[i] + cum_offset
        if prev_c > 0 and cur_o > 0:
            jmp = (cur_o - prev_c) / prev_c
            if abs(jmp) > max_jump:
                capped_o = prev_c * (1.0 + math.copysign(max_jump, jmp))
                cum_offset += capped_o - cur_o
        o[i] += cum_offset
        h[i] += cum_offset
        lo[i] += cum_offset
        c[i] += cum_offset
    df["open"], df["high"], df["low"], df["close"] = o, h, lo, c
    return compute_indicators(df)


def summarize_equity(
    daily_pnl: dict[date, float],
    start: date,
    end: date,
    capital_inr: float = CAPITAL_INR,
) -> dict[str, float]:
    """Compute simple %/yr, CAGR %, MTM max DD %, worst day, worst month, positive years."""
    items = sorted((d, v) for d, v in daily_pnl.items() if start <= d <= end)
    if not items:
        return {
            "net_inr": 0.0,
            "ann_simple_pct": 0.0,
            "cagr_pct": 0.0,
            "max_dd_pct": 0.0,
            "worst_day_inr": 0.0,
            "worst_month_inr": 0.0,
            "pos_years": 0,
            "total_years": 0,
        }
    years = max((items[-1][0] - items[0][0]).days / 365.25, 1.0 / 12.0)
    vals = np.array([v for _, v in items], dtype=float)
    cum = np.cumsum(vals)
    eq = capital_inr + cum
    peak = np.maximum.accumulate(np.insert(eq, 0, capital_inr))[1:]
    dd_pct = float(np.max((peak - eq) / peak) * 100.0)
    net_inr = float(cum[-1])
    ann_simple = (net_inr / capital_inr) / years * 100.0
    end_eq = capital_inr + net_inr
    cagr = ((end_eq / capital_inr) ** (1.0 / years) - 1.0) * 100.0 if end_eq > 0 else -100.0

    # Monthly & yearly sums
    by_month: dict[tuple[int, int], float] = {}
    by_year: dict[int, float] = {}
    for d, v in items:
        by_month[(d.year, d.month)] = by_month.get((d.year, d.month), 0.0) + v
        by_year[d.year] = by_year.get(d.year, 0.0) + v
    return {
        "net_inr": round(net_inr, 0),
        "ann_simple_pct": round(ann_simple, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(dd_pct, 2),
        "worst_day_inr": round(float(np.min(vals)), 0),
        "worst_month_inr": round(min(by_month.values()), 0),
        "pos_years": sum(1 for v in by_year.values() if v > 0),
        "total_years": len(by_year),
    }


def run_nse_live_book_equity(
    days_range: tuple[date, date] | None = None,
) -> dict[date, float]:
    """Run live NSE book (SWING_CREDIT + FAR_STRANGLE) via DailyMarket and return daily MTM."""
    from ai_automator.backtest.daily_market import DailyMarket
    from ai_automator.backtest.engine import EngineConfig, run_playbook_backtest
    from ai_automator.config import load_config
    from ai_automator.strategies.playbook import PlaybookParams

    cfg = load_config("config/settings.yaml")
    params = PlaybookParams(enabled=tuple(cfg.runtime.rules_strategies))
    ec = EngineConfig(name="nse-live-baseline", risk=cfg.risk, params=params)
    daily_pnl: dict[date, float] = {}
    for ds in ("data/nse_bhavcopy/fo_daily_old.parquet", "data/nse_bhavcopy/fo_daily.parquet"):
        if not Path(ds).exists():
            continue
        mkt = DailyMarket(ds, symbols=list(cfg.runtime.rules_symbols))
        days = mkt.trading_days
        if days_range is not None:
            days = [d for d in days if days_range[0] <= d <= days_range[1]]
        if not days:
            continue
        res = run_playbook_backtest(mkt, cfg, ec, days=days)
        eq = res.equity_mtm
        prev = 0.0
        for d in sorted(eq):
            daily_pnl[d] = eq[d] - prev
            prev = eq[d]
    return daily_pnl


def portfolio_correlation_stats(
    nse_daily: dict[date, float],
    mcx_daily: dict[date, float],
    start: date,
    end: date,
) -> dict[str, float]:
    """Compute weekly & monthly P&L correlation and MCX return during NSE's worst 10 weeks."""
    dates = sorted(set(nse_daily) | set(mcx_daily))
    dates = [d for d in dates if start <= d <= end]
    if not dates:
        return {}
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "nse": [nse_daily.get(d, 0.0) for d in dates],
            "mcx": [mcx_daily.get(d, 0.0) for d in dates],
        }
    ).set_index("date")
    wk = df.resample("W-FRI").sum()
    mo = df.resample("ME").sum()
    worst10 = wk.nsmallest(10, "nse")
    return {
        "weekly_corr": round(float(wk["nse"].corr(wk["mcx"])), 3),
        "monthly_corr": round(float(mo["nse"].corr(mo["mcx"])), 3),
        "nse_worst10_wk_sum_inr": round(float(worst10["nse"].sum()), 0),
        "mcx_in_nse_worst10_wk_inr": round(float(worst10["mcx"].sum()), 0),
    }


def goldbees_validation(
    strategy: str,
    cost_model: MCXCostModel | None = None,
) -> dict[str, dict[str, float]]:
    """Run the strategy on real Upstox GOLDBEES (zero roll gaps) vs GOLDTEN proxy."""
    if not UPSTOX_GOLDBEES_PARQUET.exists():
        return {}
    gb = pd.read_parquet(UPSTOX_GOLDBEES_PARQUET).sort_values("date").reset_index(drop=True)
    # Scale GOLDBEES (~103) to ~10g gold notional (~129k) with multiplier=1 like GOLDTEN
    scale = 1250.0
    gb_scaled = pd.DataFrame(
        {
            "date": gb["date"],
            "open": gb["open"] * scale,
            "high": gb["high"] * scale,
            "low": gb["low"] * scale,
            "close": gb["close"] * scale,
            "volume": gb["volume"],
        }
    )
    gb_spec = {
        "GOLDBEES_10G": MCXContractSpec(
            symbol="GOLDBEES_10G",
            yf_ticker="GOLDBEES",
            multiplier=1.0,
            margin_pct=0.13,
            rolls_per_yr=0,
            roll_months=frozenset(),
            unit_scale=1.0,
            upstox_asset="GOLDBEES",
        )
    }
    goldten_bars = {"GOLDTEN": load_mcx_bars()["GOLDTEN"]}
    goldten_spec = {"GOLDTEN": CONTRACTS["GOLDTEN"]}

    res_gb = run_mcx_strategy(
        {"GOLDBEES_10G": gb_scaled}, strategy, specs=gb_spec, cost_model=cost_model
    )
    res_gt = run_mcx_strategy(goldten_bars, strategy, specs=goldten_spec, cost_model=cost_model)

    out: dict[str, dict[str, float]] = {}
    for label, s_str, e_str in PERIODS:
        s_d, e_d = date.fromisoformat(s_str), date.fromisoformat(e_str)
        out[f"GOLDBEES_{label}"] = summarize_equity(res_gb.daily_mtm_pnl, s_d, e_d)
        out[f"GOLDTEN_{label}"] = summarize_equity(res_gt.daily_mtm_pnl, s_d, e_d)
    return out


def roll_jump_diagnostics(bars: dict[str, pd.DataFrame]) -> dict[str, dict[str, int | float]]:
    diag: dict[str, dict[str, int | float]] = {}
    for sym, df in bars.items():
        pos = df[df["close"] > 0].copy()
        ret = pos["close"].pct_change().dropna()
        big = int((ret.abs() > 0.10).sum())
        max_up = float(ret.max() * 100.0) if not ret.empty else 0.0
        max_dn = float(ret.min() * 100.0) if not ret.empty else 0.0
        diag[sym] = {
            "days_gt_10pct": big,
            "max_1d_up_pct": round(max_up, 1),
            "max_1d_dn_pct": round(max_dn, 1),
            "non_pos_days": int((df["close"] <= 0).sum()),
        }
    return diag


def full_report() -> dict:
    bars = load_mcx_bars()
    cal = json.loads(CALIBRATION_JSON.read_text()) if CALIBRATION_JSON.exists() else {}
    cm_base = MCXCostModel()
    cm_2x = MCXCostModel(half_spread_bps=10.0, stop_slip_bps=30.0)

    strat_tables: dict[str, dict[str, dict[str, float]]] = {}
    dev_scores: dict[str, float] = {}
    results_base: dict[str, MCXBacktestResult] = {}

    for strat in STRATEGIES:
        res = run_mcx_strategy(bars, strat, cost_model=cm_base)
        results_base[strat] = res
        strat_tables[strat] = {}
        for label, s_str, e_str in PERIODS:
            stats = summarize_equity(
                res.daily_mtm_pnl, date.fromisoformat(s_str), date.fromisoformat(e_str)
            )
            stats["trades"] = sum(
                1
                for t in res.trades
                if date.fromisoformat(s_str) <= t.entry_date <= date.fromisoformat(e_str)
            )
            strat_tables[strat][label] = stats
        dev = strat_tables[strat]["2010-19"]
        dev_scores[strat] = (
            (dev["ann_simple_pct"] / max(dev["max_dd_pct"], 0.1)) if dev["pos_years"] >= 5 else -1.0
        )

    best_strat = max(STRATEGIES, key=lambda s: dev_scores[s])
    best_res = results_base[best_strat]
    best_2x = run_mcx_strategy(bars, best_strat, cost_model=cm_2x)
    best_capped = run_mcx_strategy(bars, best_strat, cost_model=cm_base, max_day_jump_cap=0.10)

    # Per-commodity & long/short breakdown for best_strat
    per_comm: dict[str, dict[str, dict[str, float]]] = {}
    for sym in CONTRACTS:
        per_comm[sym] = {}
        for label, s_str, e_str in PERIODS:
            s_d, e_d = date.fromisoformat(s_str), date.fromisoformat(e_str)
            ts = [t for t in best_res.trades if t.symbol == sym and s_d <= t.entry_date <= e_d]
            net = sum(t.net_pnl_inr for t in ts)
            long_net = sum(t.net_pnl_inr for t in ts if t.direction > 0)
            short_net = sum(t.net_pnl_inr for t in ts if t.direction < 0)
            wins = sum(1 for t in ts if t.net_pnl_inr > 0)
            per_comm[sym][label] = {
                "trades": len(ts),
                "win_pct": round(100.0 * wins / len(ts), 1) if ts else 0.0,
                "net_inr": round(net, 0),
                "long_inr": round(long_net, 0),
                "short_inr": round(short_net, 0),
            }

    # NSE live book + Combined portfolio
    nse_daily = run_nse_live_book_equity()
    mcx_daily = best_res.daily_mtm_pnl
    mcx_2x_daily = best_2x.daily_mtm_pnl
    comb_daily: dict[date, float] = {}
    comb_2x_daily: dict[date, float] = {}
    for d in sorted(set(nse_daily) | set(mcx_daily)):
        comb_daily[d] = nse_daily.get(d, 0.0) + mcx_daily.get(d, 0.0)
        comb_2x_daily[d] = nse_daily.get(d, 0.0) + mcx_2x_daily.get(d, 0.0)

    portfolio: dict[str, dict] = {}
    corrs: dict[str, dict] = {}
    for label, s_str, e_str in PERIODS:
        s_d, e_d = date.fromisoformat(s_str), date.fromisoformat(e_str)
        portfolio[label] = {
            "NSE_ONLY": summarize_equity(nse_daily, s_d, e_d),
            "MCX_ONLY": summarize_equity(mcx_daily, s_d, e_d),
            "MCX_2X_SLIP": summarize_equity(mcx_2x_daily, s_d, e_d),
            "MCX_CAPPED_10PCT": summarize_equity(best_capped.daily_mtm_pnl, s_d, e_d),
            "COMBINED": summarize_equity(comb_daily, s_d, e_d),
            "COMBINED_2X_MCX_SLIP": summarize_equity(comb_2x_daily, s_d, e_d),
        }
        corrs[label] = portfolio_correlation_stats(nse_daily, mcx_daily, s_d, e_d)

    return {
        "calibration": cal,
        "roll_diagnostics": roll_jump_diagnostics(bars),
        "strategies": strat_tables,
        "dev_selected": best_strat,
        "april_2020_events": best_res.aprils_2020_events,
        "skipped_margin": best_res.skipped_margin,
        "skipped_risk": best_res.skipped_risk,
        "per_commodity": per_comm,
        "goldbees_check": goldbees_validation(best_strat, cm_base),
        "portfolio": portfolio,
        "correlations": corrs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MCX Mini/Micro trend backtest")
    parser.add_argument(
        "--fetch", action="store_true", help="Download global + Upstox calibration data"
    )
    parser.add_argument(
        "--report", action="store_true", help="Run full backtest & print JSON report"
    )
    args = parser.parse_args()

    if args.fetch:
        cal = fetch_data()
        print("Calibration saved:", json.dumps(cal, indent=2))
    if args.report or not args.fetch:
        rep = full_report()
        out_path = RESEARCH_DIR / "report.json"
        out_path.write_text(json.dumps(rep, indent=2))
        print(f"Saved full report to {out_path}")
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
