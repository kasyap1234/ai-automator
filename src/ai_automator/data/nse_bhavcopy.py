"""NSE F&O daily bhavcopy (UDiFF format, published since 8 Jul 2024): download + dataset build.

Each trading day NSE publishes every derivative contract's OHLC, close, OI, volume, underlying
price and lot size. That is enough to backtest the *positional* playbook (entries near the
close, exits judged at the open / close) over years and across regimes, which the few months
of intraday Upstox recordings cannot cover.

Usage::

    python -m ai_automator.data.nse_bhavcopy download --start 2024-07-08 --end 2026-11-27
    python -m ai_automator.data.nse_bhavcopy build
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import httpx
import pandas as pd

RAW_DIR = Path("data/nse_bhavcopy/raw")
DATASET = Path("data/nse_bhavcopy/fo_daily.parquet")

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

_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36"
)
# Same UDiFF layout on both exchanges; BSE (SENSEX) serves a plain CSV, NSE a zip.
_SOURCES = {
    "NSE": {
        "url": "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d}_F_0000.csv.zip",
        "file": "fo_{d}.csv.zip",
        "referer": "https://www.nseindia.com/",
        "magic": b"PK",
    },
    "BSE": {
        "url": "https://www.bseindia.com/download/Bhavcopy/Derivative/BhavCopy_BSE_FO_0_0_0_{d}_F_0000.CSV",
        "file": "bse_fo_{d}.csv",
        "referer": "https://www.bseindia.com/",
        "magic": b"TradDt",
    },
    # pre-UDiFF NSE format (up to 5 Jul 2024): no underlying price or lot size columns
    "NSE_OLD": {
        "url": "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{y}/{mon}/fo{dd}{mon}{y}bhav.csv.zip",
        "file": "fo_old_{d}.csv.zip",
        "referer": "https://www.nseindia.com/",
        "magic": b"PK",
    },
}
_MISSING = "missing.txt"  # weekdays with no file (holidays) so resumes skip them
UDIFF_START = date(2024, 7, 8)
OLD_START, OLD_END = date(2010, 1, 1), date(2024, 7, 5)


def bhavcopy_url(d: date, exchange: str = "NSE") -> str:
    return _SOURCES[exchange]["url"].format(
        d=d.strftime("%Y%m%d"), y=d.year, mon=d.strftime("%b").upper(), dd=d.strftime("%d")
    )


def _weekdays(start: date, end: date) -> list[date]:
    """Weekdays plus the full weekend sessions the calendar knows (Budget days)."""
    from ai_automator.market_calendar import nse_calendar

    special = nse_calendar().special
    out, d = [], start
    while d <= end:
        if d.weekday() < 5 or d in special:
            out.append(d)
        d += timedelta(days=1)
    return out


# NSE publishes a day's file in the evening (sometimes later): a 404 this recent is "not yet"
_RECENT_DAYS = 4


def download_range(
    start: date,
    end: date,
    raw_dir: Path = RAW_DIR,
    pause_s: float = 1.2,
    retries: int = 4,
    exchange: str = "NSE",
) -> dict[str, int]:
    """Resumable: skips files already on disk and weekdays previously recorded as missing."""
    src = _SOURCES[exchange]
    raw_dir.mkdir(parents=True, exist_ok=True)
    name = _MISSING if exchange == "NSE" else f"missing_{exchange.lower()}.txt"
    if exchange == "NSE_OLD":  # per-range file so parallel range workers never clobber it
        name = f"missing_nse_old_{start:%Y%m%d}_{end:%Y%m%d}.txt"
    missing_path = raw_dir / name
    missing = set(missing_path.read_text().split()) if missing_path.exists() else set()
    stats = {"downloaded": 0, "skipped": 0, "missing": 0, "failed": 0}
    headers = {"User-Agent": _UA, "Referer": src["referer"]}
    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        lo, hi = (OLD_START, OLD_END) if exchange == "NSE_OLD" else (UDIFF_START, end)
        for d in _weekdays(max(start, lo), min(end, hi)):
            key = d.isoformat()
            dest = raw_dir / src["file"].format(d=f"{d:%Y%m%d}")
            if dest.exists() or key in missing:
                stats["skipped"] += 1
                continue
            for attempt in range(1, retries + 1):
                try:
                    r = client.get(bhavcopy_url(d, exchange))
                except httpx.HTTPError:
                    time.sleep(pause_s * 4 * attempt)
                    continue
                magic = src["magic"]
                if r.status_code == 200 and r.content[: len(magic)] == magic:
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.rename(dest)
                    stats["downloaded"] += 1
                    break
                if r.status_code == 404 or (r.status_code == 200 and exchange != "NSE"):
                    # BSE answers a missing day with 200 + an HTML page
                    if (date.today() - d).days < _RECENT_DAYS:
                        stats["failed"] += 1  # not published yet: try again next run
                        break
                    missing.add(key)
                    missing_path.write_text("\n".join(sorted(missing)))
                    stats["missing"] += 1
                    break
                time.sleep(pause_s * 4 * attempt)  # 403/429/5xx: back off and retry
            else:
                stats["failed"] += 1
            time.sleep(pause_s)
    return stats


_KEEP = {
    "TradDt": "date",
    "FinInstrmTp": "inst",
    "TckrSymb": "symbol",
    "XpryDt": "expiry",
    "StrkPric": "strike",
    "OptnTp": "option_type",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "UndrlygPric": "underlying",
    "OpnIntrst": "oi",
    "TtlTradgVol": "volume",
    "NewBrdLotQty": "lot_size",
}


def _keep_expiries(exps, today: date, n: int, max_dte: int = 45) -> list:
    """Nearest ``n`` expiries plus every expiry within ``max_dte`` days (monthlies for condors)."""
    live = sorted(e for e in exps if e >= today)
    return sorted(set(live[:n]) | {e for e in live if (e - today).days <= max_dte})


def read_day(path: Path, symbols: set[str], strike_band: float, max_expiries: int) -> pd.DataFrame:
    """One day's bhavcopy, reduced to our symbols, near expiries and strikes near the money."""
    df = pd.read_csv(path, usecols=list(_KEEP), dtype={"OptnTp": "string"})
    df = df.rename(columns=_KEEP)
    df = df[df["symbol"].isin(symbols)]
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    futs = df[df["inst"].isin(["IDF", "STF"])]
    opts = df[df["inst"].isin(["IDO", "STO"])]
    keep_opts = []
    for _sym, g in opts.groupby("symbol"):
        exps = _keep_expiries(g["expiry"].unique(), g["date"].iloc[0], max_expiries)
        g = g[g["expiry"].isin(exps)]
        spot = float(g["underlying"].iloc[0])
        g = g[(g["strike"] - spot).abs() <= strike_band * spot]
        keep_opts.append(g)
    out = pd.concat([futs, *keep_opts], ignore_index=True)
    out["option_type"] = out["option_type"].fillna("")
    return out


def build_dataset(
    symbols: list[str],
    raw_dir: Path = RAW_DIR,
    out_path: Path = DATASET,
    strike_band: float = 0.15,
    max_expiries: int = 3,
) -> int:
    files = [f for f in sorted(raw_dir.glob("fo_*.csv.zip")) if not f.name.startswith("fo_old_")]
    files += sorted(raw_dir.glob("bse_fo_*.csv"))
    syms = set(symbols)
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    fn = partial(read_day, symbols=syms, strike_band=strike_band, max_expiries=max_expiries)
    with ProcessPoolExecutor(max_workers=6) as ex:
        frames = list(ex.map(fn, files, chunksize=16))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return len(df)


def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("--start", type=date.fromisoformat, default=UDIFF_START)
    dl.add_argument("--end", type=date.fromisoformat, default=date.today())
    dl.add_argument("--pause", type=float, default=1.2)
    dl.add_argument("--exchange", choices=sorted(_SOURCES), default="NSE")
    b = sub.add_parser("build")
    b.add_argument("--symbols", nargs="*", default=[*EXPANDED_UNIVERSE, "SENSEX"])
    sub.add_parser("build-old")
    sub.add_parser("build-old-stocks")
    args = ap.parse_args()
    if args.cmd == "download":
        stats = download_range(args.start, args.end, pause_s=args.pause, exchange=args.exchange)
        print(stats, flush=True)
    elif args.cmd == "build-old":
        print(f"rows: {build_old_dataset()}", flush=True)
    elif args.cmd == "build-old-stocks":
        n = build_old_dataset(out_path=OLD_STOCK_DATASET, symbols=set(FNO_STOCK_SECTORS))
        print(f"rows: {n}", flush=True)
    else:
        print(f"rows: {build_dataset(args.symbols)}", flush=True)


# ---------------------------------------------------------------------------- pre-UDiFF format
_OLD_INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}
OLD_DATASET = Path("data/nse_bhavcopy/fo_daily_old.parquet")
OLD_STOCK_DATASET = Path("data/nse_bhavcopy/fo_daily_old_stk.parquet")
_OLD_INST = {"FUTIDX": "IDF", "OPTIDX": "IDO", "FUTSTK": "STF", "OPTSTK": "STO"}


def _nice_lot(raw: float, is_index: bool) -> int:
    """Round a turnover-implied lot to how NSE sets them (index: x5; stocks: x25 above 100)."""
    if is_index:
        return int(round(raw / 5.0) * 5)
    step = 25 if raw >= 100 else (5 if raw >= 20 else 1)
    return int(max(1, round(raw / step) * step))


def _parity_spot(opts: pd.DataFrame, today: date, fut_px: float, r: float = 0.03) -> float | None:
    """Spot from put-call parity on near-the-money strikes of the nearest live expiry.

    ``r`` is the net carry (rate minus dividend yield) used to discount the forward; 3% fits
    the observed index futures basis (validated against NSE index closes: <=0.2% error).
    """
    import math

    live = opts[(opts["volume"] > 0) & (opts["close"] > 0)]
    exps = sorted(e for e in live["expiry"].unique() if e > today) or sorted(
        live["expiry"].unique()
    )
    if not exps:
        return None
    sub = live[live["expiry"] == exps[0]]
    ce = sub[sub["option_type"] == "CE"].set_index("strike")["close"]
    pe = sub[sub["option_type"] == "PE"].set_index("strike")["close"]
    both = ce.index.intersection(pe.index)
    if len(both) == 0:
        return None
    near = sorted(both, key=lambda k: abs(k - fut_px))[:3]
    fwd = float(pd.Series([k + ce[k] - pe[k] for k in near]).median())
    t = max(0, (exps[0] - today).days) / 365.0
    return fwd * math.exp(-r * t)


def _old_dates(col: pd.Series) -> pd.Series:
    """Old files mix 4-digit (01-JUN-2016) and 2-digit (14-May-12) years."""
    col = col.astype(str).str.strip()
    full = pd.to_datetime(col, format="%d-%b-%Y", errors="coerce")
    short = pd.to_datetime(col, format="%d-%b-%y", errors="coerce")
    return full.fillna(short).dt.date


def read_old_day(
    path: Path, symbols: set[str], strike_band: float, max_expiries: int
) -> pd.DataFrame:
    """Old NSE F&O bhavcopy -> the same columns ``read_day`` produces (index derivatives only).

    The old format has no underlying price or lot size: spot comes from put-call parity and
    the lot size from futures turnover / (contracts x price), rounded to a multiple of 5.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["INSTRUMENT"] = df["INSTRUMENT"].astype(str).str.strip()
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
    df = df[df["INSTRUMENT"].isin(list(_OLD_INST)) & df["SYMBOL"].isin(symbols)].copy()
    if df.empty:
        return pd.DataFrame()
    df["date"] = _old_dates(df["TIMESTAMP"])
    df["expiry"] = _old_dates(df["EXPIRY_DT"])
    out = pd.DataFrame(
        {
            "date": df["date"],
            "inst": df["INSTRUMENT"].map(_OLD_INST),
            "symbol": df["SYMBOL"],
            "expiry": df["expiry"],
            "strike": df["STRIKE_PR"].astype(float),
            "option_type": df["OPTION_TYP"].where(df["INSTRUMENT"].str.startswith("OPT"), ""),
            "open": df["OPEN"].astype(float),
            "high": df["HIGH"].astype(float),
            "low": df["LOW"].astype(float),
            "close": df["CLOSE"].astype(float),
            "oi": df["OPEN_INT"].astype(float),
            "volume": df["CONTRACTS"].astype(float),
            "value_lakh": df["VAL_INLAKH"].astype(float),
        }
    )
    keep = []
    for sym, g in out.groupby("symbol"):
        today = g["date"].iloc[0]
        futs = g[g["inst"].isin(["IDF", "STF"])]
        opts = g[g["inst"].isin(["IDO", "STO"])]
        if futs.empty or opts.empty:
            continue
        f = futs.sort_values("volume").iloc[-1]
        avg_px = (f["open"] + f["high"] + f["low"] + f["close"]) / 4.0
        lot = (
            _nice_lot(f["value_lakh"] * 1e5 / (f["volume"] * avg_px), sym in _OLD_INDEX_SYMBOLS)
            if f["volume"] > 0 and avg_px > 0
            else None
        )
        spot = _parity_spot(opts, today, float(f["close"]))
        if spot is None or not lot:
            continue
        exps = _keep_expiries(opts["expiry"].unique(), today, max_expiries)
        opts = opts[
            opts["expiry"].isin(exps) & ((opts["strike"] - spot).abs() <= strike_band * spot)
        ]
        g2 = pd.concat([futs, opts])
        g2 = g2.assign(underlying=spot, lot_size=int(lot))
        keep.append(g2.drop(columns="value_lakh"))
    return pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()


def build_old_dataset(
    raw_dir: Path = RAW_DIR,
    out_path: Path = OLD_DATASET,
    symbols: set[str] | None = None,
    strike_band: float = 0.15,
    max_expiries: int = 3,
    workers: int = 6,
) -> int:
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    files = sorted(raw_dir.glob("fo_old_*.csv.zip"))
    fn = partial(
        read_old_day,
        symbols=symbols or _OLD_INDEX_SYMBOLS,
        strike_band=strike_band,
        max_expiries=max_expiries,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        frames = [f for f in ex.map(fn, files, chunksize=16) if not f.empty]
    df = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return len(df)


if __name__ == "__main__":
    _main()
