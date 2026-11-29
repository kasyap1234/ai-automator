"""Historical backfill from Upstox Plus Expired Instruments & V3 Candles APIs."""

from __future__ import annotations

import asyncio
import logging
import math
import time as py_time
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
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

logger = logging.getLogger(__name__)


def round_to_tick(price: float, tick_size: float = 0.05) -> float:
    return round(round(price / tick_size) * tick_size, 4)

DEFAULT_BACKFILL_SYMBOLS: list[str] = [
    "NIFTY",
    "BANKNIFTY",
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
]

SYMBOL_REGISTRY: dict[str, dict[str, Any]] = {
    "NIFTY": {
        "instrument_key": "NSE_INDEX|Nifty 50",
        "is_index": True,
        "sector": "INDEX",
        "has_weekly_expiry": True,
        "lot_size": 65,
    },
    "BANKNIFTY": {
        "instrument_key": "NSE_INDEX|Nifty Bank",
        "is_index": True,
        "sector": "INDEX",
        "has_weekly_expiry": False,
        "lot_size": 30,
    },
    "FINNIFTY": {
        "instrument_key": "NSE_INDEX|Nifty Fin Service",
        "is_index": True,
        "sector": "INDEX",
        "has_weekly_expiry": False,
        "lot_size": 60,
    },
    "RELIANCE": {
        "instrument_key": "NSE_EQ|INE002A01018",
        "is_index": False,
        "sector": "ENERGY",
        "has_weekly_expiry": False,
        "lot_size": 500,
    },
    "HDFCBANK": {
        "instrument_key": "NSE_EQ|INE040A01034",
        "is_index": False,
        "sector": "BANKING",
        "has_weekly_expiry": False,
        "lot_size": 550,
    },
    "ICICIBANK": {
        "instrument_key": "NSE_EQ|INE090A01021",
        "is_index": False,
        "sector": "BANKING",
        "has_weekly_expiry": False,
        "lot_size": 700,
    },
    "TCS": {
        "instrument_key": "NSE_EQ|INE467B01029",
        "is_index": False,
        "sector": "IT",
        "has_weekly_expiry": False,
        "lot_size": 175,
    },
    "INFY": {
        "instrument_key": "NSE_EQ|INE009A01021",
        "is_index": False,
        "sector": "IT",
        "has_weekly_expiry": False,
        "lot_size": 400,
    },
    "SBIN": {
        "instrument_key": "NSE_EQ|INE062A01020",
        "is_index": False,
        "sector": "BANKING",
        "has_weekly_expiry": False,
        "lot_size": 750,
    },
}

SYMBOL_REGISTRY.update(
    {
        "MIDCPNIFTY": {
            "instrument_key": "NSE_INDEX|NIFTY MID SELECT",
            "is_index": True,
            "sector": "INDEX",
            "has_weekly_expiry": False,
            "lot_size": 120,
        },
        "SENSEX": {
            "instrument_key": "BSE_INDEX|SENSEX",
            "is_index": True,
            "sector": "INDEX",
            "has_weekly_expiry": True,
            "lot_size": 20,
        },
    }
)

# Liquid NSE F&O stocks for the expanded rules universe (sector drives correlation caps).
FNO_STOCK_SECTORS: dict[str, str] = {
    "RELIANCE": "ENERGY",
    "HDFCBANK": "BANKING",
    "ICICIBANK": "BANKING",
    "SBIN": "BANKING",
    "AXISBANK": "BANKING",
    "KOTAKBANK": "BANKING",
    "BAJFINANCE": "FINANCIALS",
    "INFY": "IT",
    "TCS": "IT",
    "HCLTECH": "IT",
    "LT": "INFRA",
    "BEL": "DEFENCE",
    "ITC": "FMCG",
    "HINDUNILVR": "FMCG",
    "BHARTIARTL": "TELECOM",
    "MARUTI": "AUTO",
    "M&M": "AUTO",
    "SUNPHARMA": "PHARMA",
    "TATASTEEL": "METALS",
    "ADANIENT": "CONGLOMERATE",
}

EXPANDED_UNIVERSE: list[str] = [
    "NIFTY",
    "BANKNIFTY",
    "FINNIFTY",
    "MIDCPNIFTY",
    *FNO_STOCK_SECTORS,
]


def extend_registry_from_instruments(
    symbols: list[str], instrument_rows: list[dict[str, Any]]
) -> list[str]:
    """Add missing F&O stocks to SYMBOL_REGISTRY from the public Upstox instruments file.

    Instrument key comes from the NSE_EQ row (ISIN-based); lot size from the current NSE_FO
    contract (historical backfills override it with each expired contract's own lot size).
    Returns the symbols that could not be resolved.
    """
    eq_keys: dict[str, str] = {}
    lots: dict[str, int] = {}
    for row in instrument_rows:
        seg = str(row.get("segment") or "").upper()
        tsym = str(row.get("trading_symbol") or "").upper()
        if seg == "NSE_EQ" and str(row.get("instrument_type") or "").upper() == "EQ" and tsym:
            eq_keys.setdefault(tsym, str(row.get("instrument_key") or ""))
        elif seg == "NSE_FO":
            und = str(row.get("underlying_symbol") or row.get("name") or "").upper()
            if und and row.get("lot_size"):
                lots.setdefault(und, int(row["lot_size"]))
    missing: list[str] = []
    for sym in symbols:
        sym_u = sym.upper()
        if sym_u in SYMBOL_REGISTRY:
            continue
        key = eq_keys.get(sym_u)
        if not key:
            missing.append(sym_u)
            continue
        SYMBOL_REGISTRY[sym_u] = {
            "instrument_key": key,
            "is_index": False,
            "sector": FNO_STOCK_SECTORS.get(sym_u, "BROAD"),
            "has_weekly_expiry": False,
            "lot_size": lots.get(sym_u, 1),
        }
    return missing


async def load_public_instruments(
    url: str = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz",
    cache_path: Path | str = "data/upstox_nse_instruments.json.gz",
) -> list[dict[str, Any]]:
    """Download (or reuse a <24h cache of) the public Upstox NSE instruments master."""
    import gzip
    import json
    import time as _time

    path = Path(cache_path)
    if path.exists() and _time.time() - path.stat().st_mtime < 86_400:
        raw = path.read_bytes()
    else:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            raw = resp.content
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass
    rows = json.loads(raw.decode("utf-8"))
    return rows if isinstance(rows, list) else []


_INDIA_VIX_KEY = "NSE_INDEX|India VIX"
_RISK_FREE_RATE = 0.065
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT_2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _bs_price(
    spot: float,
    strike: float,
    t_years: float,
    r: float,
    sigma: float,
    option_type: OptionType,
) -> float:
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = math.exp(-r * t_years)
    if option_type == OptionType.CE:
        return spot * _norm_cdf(d1) - strike * disc * _norm_cdf(d2)
    return strike * disc * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


def compute_bs_iv_and_greeks(
    option_price: float,
    spot: float,
    strike: float,
    tte_years: float,
    option_type: OptionType,
    r: float = _RISK_FREE_RATE,
) -> tuple[float, float, float, float, float]:
    """Compute implied volatility (%) and BS Greeks from a real market option price."""
    if spot <= 0 or strike <= 0 or option_price <= 0:
        return 15.0, (0.5 if option_type == OptionType.CE else -0.5), 0.0, 0.0, 0.0

    t_years = max(1.0 / (252.0 * 75.0), tte_years)
    disc_strike = strike * math.exp(-r * t_years)
    intrinsic = (
        max(0.0, spot - disc_strike)
        if option_type == OptionType.CE
        else max(0.0, disc_strike - spot)
    )

    sigma = 0.16
    if option_price > intrinsic + 1e-3:
        lo, hi = 0.03, 2.50
        p_lo = _bs_price(spot, strike, t_years, r, lo, option_type)
        p_hi = _bs_price(spot, strike, t_years, r, hi, option_type)
        if option_price <= p_lo:
            sigma = lo
        elif option_price >= p_hi:
            sigma = hi
        else:
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                p_mid = _bs_price(spot, strike, t_years, r, mid, option_type)
                if p_mid < option_price:
                    lo = mid
                else:
                    hi = mid
            sigma = 0.5 * (lo + hi)

    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = _norm_pdf(d1)
    disc = math.exp(-r * t_years)

    if option_type == OptionType.CE:
        delta = _norm_cdf(d1)
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * strike * disc * _norm_cdf(d2)
        )
    else:
        delta = _norm_cdf(d1) - 1.0
        theta_annual = (
            -(spot * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * strike * disc * _norm_cdf(-d2)
        )

    gamma = pdf_d1 / (spot * sigma * sqrt_t)
    vega_per_1pct = (spot * pdf_d1 * sqrt_t) / 100.0
    theta_per_day = theta_annual / 365.0
    return (
        round(sigma * 100.0, 2),
        round(delta, 4),
        round(gamma, 6),
        round(theta_per_day, 4),
        round(vega_per_1pct, 4),
    )


def synthesize_bid_ask(
    ltp: float,
    spot: float,
    strike: float,
    is_index: bool,
    tick_size: float = 0.05,
) -> tuple[float, float]:
    """Generate realistic conservative bid/ask spreads around real historical close prices."""
    px = max(tick_size, float(ltp))
    moneyness = abs(strike - spot) / spot if spot > 0 else 0.0
    if is_index:
        spread_pct = 0.25 if moneyness <= 0.01 else 0.55
    else:
        spread_pct = 0.65 if moneyness <= 0.015 else 1.10
    half_spread = max(tick_size * 0.5, px * (spread_pct / 200.0))
    bid = max(tick_size, round_to_tick(px - half_spread, tick_size))
    ask = round_to_tick(max(bid + tick_size, px + half_spread), tick_size)
    return bid, ask


def _parse_upstox_candles(
    rows: list[list[Any]],
    intraday_only: bool = False,
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"])
    records = []
    for r in rows:
        if not isinstance(r, list | tuple) or len(r) < 6:
            continue
        records.append(
            {
                "timestamp": r[0],
                "open": r[1],
                "high": r[2],
                "low": r[3],
                "close": r[4],
                "volume": r[5],
                "oi": r[6] if len(r) > 6 else 0,
            }
        )
    if not records:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"])
    df = pd.DataFrame(records)
    idx = pd.to_datetime(df["timestamp"], utc=False)
    if idx.dt.tz is None:
        idx = idx.dt.tz_localize(IST)
    else:
        idx = idx.dt.tz_convert(IST)
    df.index = idx
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["oi"] = pd.to_numeric(df["oi"], errors="coerce").fillna(0).astype(int)
    df = df[["open", "high", "low", "close", "volume", "oi"]].sort_index()
    df = df.loc[~df.index.duplicated(keep="last")]
    if intraday_only and not df.empty:
        times = df.index.tz_convert(IST).time
        mask = [(time(9, 15) <= t <= time(15, 25)) for t in times]
        df = df.loc[mask]
    return df


class _RateLimiter:
    """Async pacer keeping request rate safely below Upstox per-minute limits."""

    def __init__(self, min_interval_s: float = 0.15) -> None:
        self.min_interval_s = min_interval_s
        self._lock = asyncio.Lock()
        self._next_ts = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = py_time.monotonic()
            if now < self._next_ts:
                await asyncio.sleep(self._next_ts - now)
            self._next_ts = max(now, self._next_ts) + self.min_interval_s


async def _api_get_retry(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    path: str,
    params: dict[str, Any] | None = None,
    max_attempts: int = 10,
    limiter: _RateLimiter | None = None,
) -> dict[str, Any]:
    for attempt in range(1, max_attempts + 1):
        async with sem:
            if limiter is not None:
                await limiter.wait()
            try:
                resp = await client.get(path, params=params)
                if resp.status_code == 429:
                    if attempt == max_attempts:
                        resp.raise_for_status()
                    retry_after = 0.0
                    try:
                        retry_after = float(resp.headers.get("Retry-After", 0))
                    except (TypeError, ValueError):
                        retry_after = 0.0
                    # Upstox caps ~2000 requests / 30 min per user: a burst of 429s means the
                    # rolling window is full, so wait long enough for it to drain.
                    await asyncio.sleep(max(min(30.0 * attempt, 180.0), retry_after))
                    continue
                if resp.status_code in {500, 502, 503, 504}:
                    if attempt == max_attempts:
                        resp.raise_for_status()
                    await asyncio.sleep(0.8 * (2 ** (attempt - 1)))
                    continue
                if resp.status_code == 400 or resp.status_code == 404:
                    return {"status": "empty", "data": {}}
                resp.raise_for_status()
                data = resp.json()
                return data if isinstance(data, dict) else {"data": data}
            except httpx.HTTPError:
                if attempt == max_attempts:
                    raise
                await asyncio.sleep(0.8 * (2 ** (attempt - 1)))
    return {"status": "empty", "data": {}}


async def _fetch_v3_candles_chunked(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    instrument_key: str,
    unit: str,
    interval: int,
    from_date: date,
    to_date: date,
    chunk_days: int = 25,
    intraday_only: bool = True,
    limiter: _RateLimiter | None = None,
) -> pd.DataFrame:
    encoded_key = quote(instrument_key, safe="")
    frames: list[pd.DataFrame] = []
    cur_start = from_date
    while cur_start <= to_date:
        cur_end = min(to_date, cur_start + timedelta(days=chunk_days - 1))
        path = (
            f"/v3/historical-candle/{encoded_key}/{unit}/{interval}/"
            f"{cur_end.isoformat()}/{cur_start.isoformat()}"
        )
        res = await _api_get_retry(client, sem, path, limiter=limiter)
        rows = (res.get("data") or {}).get("candles") or []
        df = _parse_upstox_candles(rows, intraday_only=intraday_only)
        if not df.empty:
            frames.append(df)
        cur_start = cur_end + timedelta(days=1)

    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"])
    combined = pd.concat(frames).sort_index()
    return combined.loc[~combined.index.duplicated(keep="last")]


async def _fetch_expired_candles(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    instrument_key: str,
    interval: str,
    from_date: date,
    to_date: date,
    chunk_days: int = 25,
    limiter: _RateLimiter | None = None,
) -> pd.DataFrame:
    encoded_key = quote(instrument_key, safe="")
    frames: list[pd.DataFrame] = []
    cur_start = from_date
    while cur_start <= to_date:
        cur_end = min(to_date, cur_start + timedelta(days=chunk_days - 1))
        path = (
            f"/v2/expired-instruments/historical-candle/{encoded_key}/"
            f"{interval}/{cur_end.isoformat()}/{cur_start.isoformat()}"
        )
        res = await _api_get_retry(client, sem, path, limiter=limiter)
        rows = (res.get("data") or {}).get("candles") or []
        df = _parse_upstox_candles(rows, intraday_only=True)
        if not df.empty:
            frames.append(df)
        cur_start = cur_end + timedelta(days=1)

    if not frames:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"])
    combined = pd.concat(frames).sort_index()
    return combined.loc[~combined.index.duplicated(keep="last")]


def _select_covering_expiries(
    available: list[date],
    start_date: date,
    end_date: date,
    is_index: bool,
    has_weekly: bool,
) -> list[date]:
    min_dte = 1 if (is_index and has_weekly) else 3
    selected: list[date] = []
    for exp in sorted(set(available)):
        # Expiry must still be valid for at least part of [start_date, end_date]
        if exp < start_date + timedelta(days=min_dte):
            continue
        # Don't pull expiries way past end_date if an earlier expiry already covers end_date
        selected.append(exp)
        if (exp - end_date).days >= min_dte:
            break
    return selected


def _infer_strike_step(strikes: list[float]) -> float:
    if len(strikes) < 2:
        return 50.0
    diffs = sorted({round(b - a, 4) for a, b in zip(strikes, strikes[1:], strict=False) if b > a})
    return diffs[0] if diffs else 50.0


async def backfill_upstox_range(
    access_token: str,
    output_dir: Path | str,
    start_date: date,
    end_date: date,
    symbols: list[str] | None = None,
    strike_band_steps: int = 6,
    max_concurrency: int = 3,
    min_request_interval_s: float = 0.15,
) -> dict[str, Any]:
    """Backfill pure-real Upstox expired options + spot + VIX data into Parquet."""
    if not access_token:
        raise ValueError("Upstox access_token is required for backfill")
    if start_date > end_date:
        raise ValueError("start_date must be <= end_date")

    target_syms = [s.strip().upper() for s in (symbols or DEFAULT_BACKFILL_SYMBOLS) if s.strip()]
    if any(sym not in SYMBOL_REGISTRY for sym in target_syms):
        extend_registry_from_instruments(target_syms, await load_public_instruments())
    for sym in target_syms:
        if sym not in SYMBOL_REGISTRY:
            raise ValueError(
                f"Symbol {sym!r} not in SYMBOL_REGISTRY; supported: {sorted(SYMBOL_REGISTRY)}"
            )

    out_path = Path(output_dir)
    recorder = SessionRecorder(out_path)
    sem = asyncio.Semaphore(max_concurrency)
    limiter = _RateLimiter(min_interval_s=min_request_interval_s)
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {access_token}",
    }

    universe_items: list[UnderlyingUniverseItem] = []
    stats: dict[str, Any] = {
        "output_dir": str(out_path),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "symbols": {},
        "breadth_rows": 0,
    }

    async with httpx.AsyncClient(
        base_url="https://api.upstox.com",
        headers=headers,
        timeout=25.0,
    ) as client:
        # 1. Fetch India VIX 15m candles across window
        vix_df = await _fetch_v3_candles_chunked(
            client,
            sem,
            _INDIA_VIX_KEY,
            "minutes",
            15,
            start_date - timedelta(days=5),
            end_date,
            intraday_only=True,
            limiter=limiter,
        )
        vix_by_ts: dict[datetime, float] = {}
        if not vix_df.empty:
            for ts_idx, row in vix_df.iterrows():
                dt = ts_idx.to_pydatetime()
                if start_date <= dt.date() <= end_date:
                    vix_val = float(row["close"])
                    vix_by_ts[dt] = vix_val
                    recorder.record_breadth(MarketBreadth(timestamp=dt, india_vix=vix_val))
                    stats["breadth_rows"] += 1

        # 2. Process each symbol
        for sym in target_syms:
            meta = SYMBOL_REGISTRY[sym]
            inst_key = str(meta["instrument_key"])
            is_index = bool(meta["is_index"])
            sector = str(meta["sector"])
            has_weekly = bool(meta["has_weekly_expiry"])
            default_lot = int(meta["lot_size"])

            # Fetch spot candles across all 4 timeframes with warm-up history
            c5, c15, c1h, c1d = await asyncio.gather(
                _fetch_v3_candles_chunked(
                    client,
                    sem,
                    inst_key,
                    "minutes",
                    5,
                    start_date - timedelta(days=15),
                    end_date,
                    limiter=limiter,
                ),
                _fetch_v3_candles_chunked(
                    client,
                    sem,
                    inst_key,
                    "minutes",
                    15,
                    start_date - timedelta(days=20),
                    end_date,
                    limiter=limiter,
                ),
                _fetch_v3_candles_chunked(
                    client,
                    sem,
                    inst_key,
                    "hours",
                    1,
                    start_date - timedelta(days=45),
                    end_date,
                    limiter=limiter,
                ),
                _fetch_v3_candles_chunked(
                    client,
                    sem,
                    inst_key,
                    "days",
                    1,
                    start_date - timedelta(days=160),
                    end_date,
                    chunk_days=180,
                    intraday_only=False,
                    limiter=limiter,
                ),
            )

            # Fetch expired expiries covering [start_date, end_date]
            exp_res = await _api_get_retry(
                client,
                sem,
                "/v2/expired-instruments/expiries",
                params={"instrument_key": inst_key},
                limiter=limiter,
            )
            all_exps = [date.fromisoformat(str(x)[:10]) for x in (exp_res.get("data") or [])]
            chosen_exps = _select_covering_expiries(
                all_exps, start_date, end_date, is_index=is_index, has_weekly=has_weekly
            )

            sym_lot_size = default_lot
            futures_candles_by_exp: dict[date, pd.DataFrame] = {}
            chains_written = 0
            contracts_fetched = 0

            # Spot close series (5m) indexed by timestamp for BS Greeks & moneyness
            spot_5m_map: dict[pd.Timestamp, float] = (
                {idx: float(r["close"]) for idx, r in c5.iterrows()} if not c5.empty else {}
            )

            for idx_exp, exp in enumerate(chosen_exps):
                if idx_exp == 0:
                    active_start = start_date
                elif has_weekly:
                    active_start = max(start_date, chosen_exps[idx_exp - 1] - timedelta(days=1))
                else:
                    active_start = max(start_date, chosen_exps[idx_exp - 1] - timedelta(days=3))
                win_start = max(active_start - timedelta(days=2), exp - timedelta(days=40))
                win_end = min(end_date, exp)
                if win_start > win_end:
                    continue

                opt_res, fut_res = await asyncio.gather(
                    _api_get_retry(
                        client,
                        sem,
                        "/v2/expired-instruments/option/contract",
                        params={"instrument_key": inst_key, "expiry_date": exp.isoformat()},
                        limiter=limiter,
                    ),
                    _api_get_retry(
                        client,
                        sem,
                        "/v2/expired-instruments/future/contract",
                        params={"instrument_key": inst_key, "expiry_date": exp.isoformat()},
                        limiter=limiter,
                    ),
                )
                opt_contracts = opt_res.get("data") or []
                fut_contracts = fut_res.get("data") or []
                if not opt_contracts:
                    continue

                sym_lot_size = int(opt_contracts[0].get("lot_size") or sym_lot_size)

                # Fetch nearest future 5m candles for futures_price / futures_oi / index volume
                fut_df = pd.DataFrame()
                if fut_contracts:
                    fut_key = str(fut_contracts[0].get("instrument_key") or "")
                    if fut_key:
                        fut_df = await _fetch_expired_candles(
                            client,
                            sem,
                            fut_key,
                            "5minute",
                            win_start,
                            win_end,
                            limiter=limiter,
                        )
                        if not fut_df.empty:
                            futures_candles_by_exp[exp] = fut_df

                # Determine spot range during [active_start, win_end]
                c5_in_win = (
                    c5.loc[(c5.index.date >= active_start) & (c5.index.date <= win_end)]
                    if not c5.empty
                    else pd.DataFrame()
                )
                if c5_in_win.empty:
                    continue
                min_spot = float(c5_in_win["low"].min())
                max_spot = float(c5_in_win["high"].max())

                strikes = sorted({float(c["strike_price"]) for c in opt_contracts})
                step = _infer_strike_step(strikes)
                lo_strike = min_spot - strike_band_steps * step
                hi_strike = max_spot + strike_band_steps * step

                filtered_contracts = [
                    c
                    for c in opt_contracts
                    if lo_strike <= float(c["strike_price"]) <= hi_strike
                    and str(c.get("instrument_type", "")).upper() in {"CE", "PE"}
                ]

                async def _load_opt(
                    c_meta: dict[str, Any],
                    w_start: date = win_start,
                    w_end: date = win_end,
                ) -> tuple[dict[str, Any], pd.DataFrame]:
                    df_opt = await _fetch_expired_candles(
                        client,
                        sem,
                        str(c_meta["instrument_key"]),
                        "5minute",
                        w_start,
                        w_end,
                        limiter=limiter,
                    )
                    return c_meta, df_opt

                opt_results = await asyncio.gather(*(_load_opt(c) for c in filtered_contracts))
                contracts_fetched += len(opt_results)

                # Organize per-contract bars by timestamp & track cum volume / prev-day OI
                bars_by_ts: dict[
                    pd.Timestamp, list[tuple[dict[str, Any], float, int, int, int]]
                ] = defaultdict(list)
                for c_meta, df_opt in opt_results:
                    if df_opt.empty:
                        continue
                    df_opt = df_opt.copy()
                    df_opt["bar_date"] = df_opt.index.date
                    df_opt["cum_vol"] = df_opt.groupby("bar_date")["volume"].cumsum().astype(int)

                    prev_day_last_oi: dict[date, int] = {}
                    daily_last = df_opt.groupby("bar_date")["oi"].last()
                    dates_sorted = sorted(daily_last.index)
                    for idx_d, d_val in enumerate(dates_sorted):
                        if idx_d > 0:
                            prev_day_last_oi[d_val] = int(daily_last[dates_sorted[idx_d - 1]])
                        else:
                            day_first = df_opt.loc[df_opt["bar_date"] == d_val, "oi"].iloc[0]
                            prev_day_last_oi[d_val] = int(day_first)

                    for ts_idx, r in df_opt.iterrows():
                        d_val = ts_idx.date()
                        if not (active_start <= d_val <= win_end):
                            continue
                        ltp = float(r["close"])
                        if ltp <= 0:
                            continue
                        oi = int(r["oi"])
                        oi_chg = oi - prev_day_last_oi.get(d_val, oi)
                        cum_vol = int(r["cum_vol"])
                        bars_by_ts[ts_idx].append((c_meta, ltp, oi, oi_chg, cum_vol))

                # Prepare futures lookup by timestamp
                fut_by_ts: dict[pd.Timestamp, tuple[float, int, int]] = {}
                if not fut_df.empty:
                    fut_dates = sorted({idx.date() for idx in fut_df.index})
                    fut_daily_oi = fut_df.groupby(fut_df.index.date)["oi"].last()
                    fut_prev_oi: dict[date, int] = {}
                    for i_d, d_v in enumerate(fut_dates):
                        fut_prev_oi[d_v] = (
                            int(fut_daily_oi[fut_dates[i_d - 1]])
                            if i_d > 0
                            else int(fut_df.loc[fut_df.index.date == d_v, "oi"].iloc[0])
                        )
                    for ts_idx, r in fut_df.iterrows():
                        d_v = ts_idx.date()
                        f_oi = int(r["oi"])
                        fut_by_ts[ts_idx] = (
                            float(r["close"]),
                            f_oi,
                            f_oi - fut_prev_oi.get(d_v, f_oi),
                        )

                # Build OptionChainSnapshot for each 5m bar
                for ts_idx in sorted(bars_by_ts):
                    spot = spot_5m_map.get(ts_idx)
                    if spot is None or spot <= 0:
                        continue
                    dt_ist = ts_idx.to_pydatetime()
                    exp_dt = datetime(exp.year, exp.month, exp.day, 15, 30, tzinfo=IST)
                    tte_years = max(
                        1.0 / (252.0 * 75.0),
                        (exp_dt - dt_ist).total_seconds() / (365.0 * 86400.0),
                    )
                    contract_objs: list[OptionContract] = []
                    for c_meta, ltp, oi, oi_chg, cum_vol in bars_by_ts[ts_idx]:
                        strike = float(c_meta["strike_price"])
                        opt_type = OptionType(str(c_meta["instrument_type"]).upper())
                        strike_lbl = int(strike) if strike.is_integer() else strike
                        exp_tag = exp.strftime("%y%m%d")
                        contract_sym = f"{sym}_{exp_tag}_{strike_lbl}_{opt_type.value}"
                        bid, ask = synthesize_bid_ask(
                            ltp=ltp, spot=spot, strike=strike, is_index=is_index
                        )
                        iv, delta, gamma, theta, vega = compute_bs_iv_and_greeks(
                            option_price=ltp,
                            spot=spot,
                            strike=strike,
                            tte_years=tte_years,
                            option_type=opt_type,
                        )
                        contract_objs.append(
                            OptionContract(
                                symbol=contract_sym,
                                underlying=sym,
                                expiry=exp,
                                strike=strike,
                                option_type=opt_type,
                                ltp=round(ltp, 2),
                                bid=bid,
                                ask=ask,
                                oi=oi,
                                oi_change=oi_chg,
                                volume=cum_vol,
                                iv=iv,
                                delta=delta,
                                gamma=gamma,
                                theta=theta,
                                vega=vega,
                                lot_size=int(c_meta.get("lot_size") or sym_lot_size),
                            )
                        )
                    if contract_objs:
                        fut_info = fut_by_ts.get(ts_idx)
                        recorder.record_option_chain(
                            OptionChainSnapshot(
                                underlying=sym,
                                spot_price=spot,
                                futures_price=fut_info[0] if fut_info else None,
                                futures_oi=fut_info[1] if fut_info else None,
                                futures_oi_change=fut_info[2] if fut_info else None,
                                timestamp=dt_ist,
                                expiry=exp,
                                contracts=contract_objs,
                            )
                        )
                        chains_written += 1

            # Enrich index spot intraday volume from nearest futures so VWAP & RVOL work
            if is_index and futures_candles_by_exp:
                all_fut_5m = pd.concat(futures_candles_by_exp.values()).sort_index()
                all_fut_5m = all_fut_5m.loc[~all_fut_5m.index.duplicated(keep="first")]
                if not c5.empty and not all_fut_5m.empty:
                    aligned_vol = all_fut_5m["volume"].reindex(c5.index).fillna(0)
                    c5.loc[c5["volume"] == 0, "volume"] = aligned_vol.loc[c5["volume"] == 0]
                if not c15.empty and not all_fut_5m.empty:
                    fut_15 = all_fut_5m["volume"].resample("15min").sum()
                    aligned_15 = fut_15.reindex(c15.index).fillna(0)
                    c15.loc[c15["volume"] == 0, "volume"] = aligned_15.loc[c15["volume"] == 0]

            recorder.record_candles(sym, Timeframe.M5, c5)
            recorder.record_candles(sym, Timeframe.M15, c15)
            recorder.record_candles(sym, Timeframe.H1, c1h)
            recorder.record_candles(sym, Timeframe.D1, c1d)

            universe_items.append(
                UnderlyingUniverseItem(
                    symbol=sym,
                    exchange="NSE",
                    is_index=is_index,
                    sector=sector,
                    lot_size=sym_lot_size,
                    has_weekly_expiry=has_weekly,
                )
            )
            stats["symbols"][sym] = {
                "lot_size": sym_lot_size,
                "expiries_fetched": [e.isoformat() for e in chosen_exps],
                "contracts_fetched": contracts_fetched,
                "option_chain_snapshots": chains_written,
                "candles_5m": len(c5),
                "candles_15m": len(c15),
                "candles_1d": len(c1d),
            }
            logger.info("Backfilled %s: %s", sym, stats["symbols"][sym])
            recorder.record_universe(universe_items)
            recorder.flush()

    return stats
