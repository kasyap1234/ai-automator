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
_URL = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d}_F_0000.csv.zip"
_HEADERS = {
    # Generic browser UA: NSE's archive host rejects default client UAs.
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36",
    "Referer": "https://www.nseindia.com/",
}
_MISSING = "missing.txt"  # weekdays with no file (holidays) so resumes skip them
UDIFF_START = date(2024, 7, 8)


def bhavcopy_url(d: date) -> str:
    return _URL.format(d=d.strftime("%Y%m%d"))


def _weekdays(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def download_range(
    start: date, end: date, raw_dir: Path = RAW_DIR, pause_s: float = 1.2, retries: int = 4
) -> dict[str, int]:
    """Resumable: skips files already on disk and weekdays previously recorded as missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing_path = raw_dir / _MISSING
    missing = set(missing_path.read_text().split()) if missing_path.exists() else set()
    stats = {"downloaded": 0, "skipped": 0, "missing": 0, "failed": 0}
    with httpx.Client(headers=_HEADERS, timeout=30.0, follow_redirects=True) as client:
        for d in _weekdays(max(start, UDIFF_START), end):
            key = d.isoformat()
            dest = raw_dir / f"fo_{d:%Y%m%d}.csv.zip"
            if dest.exists() or key in missing:
                stats["skipped"] += 1
                continue
            for attempt in range(1, retries + 1):
                try:
                    r = client.get(bhavcopy_url(d))
                except httpx.HTTPError:
                    time.sleep(pause_s * 4 * attempt)
                    continue
                if r.status_code == 200 and r.content[:2] == b"PK":
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(r.content)
                    tmp.rename(dest)
                    stats["downloaded"] += 1
                    break
                if r.status_code == 404:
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
        exps = sorted(e for e in g["expiry"].unique() if e >= g["date"].iloc[0])[:max_expiries]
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
    files = sorted(raw_dir.glob("fo_*.csv.zip"))
    syms = set(symbols)
    frames = [read_day(f, syms, strike_band, max_expiries) for f in files]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return len(df)


def _main() -> None:
    from ai_automator.data.upstox_backfill import EXPANDED_UNIVERSE

    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("--start", type=date.fromisoformat, default=UDIFF_START)
    dl.add_argument("--end", type=date.fromisoformat, default=date.today())
    dl.add_argument("--pause", type=float, default=1.2)
    b = sub.add_parser("build")
    b.add_argument("--symbols", nargs="*", default=[s for s in EXPANDED_UNIVERSE if s != "SENSEX"])
    args = ap.parse_args()
    if args.cmd == "download":
        print(download_range(args.start, args.end, pause_s=args.pause), flush=True)
    else:
        print(f"rows: {build_dataset(args.symbols)}", flush=True)


if __name__ == "__main__":
    _main()
