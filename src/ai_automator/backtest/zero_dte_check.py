"""Expiry-day check: bhavcopy open prints (what the 0DTE backtest sells at) vs recorded quotes.

The 0DTE strangle/straddle backtest (``ohlc_straddle``) sells at each leg's 09:15 open print
and judges per-leg stops on the day high. Its edge is about the size of the uncertainty in
those prints (docs/strategy-review-0dte-2026-12-05.md). This replays every expiry day the live
daemon recorded (``data/recordings/live/<date>/option_chains.parquet``, 5-min chains with
bid/ask) and compares, for the strikes the backtest picks:

- entry: the open prints vs the recorded bid at the first snapshot at or after ``--entry``;
  "gap" is how much less a real seller got, as a share of the open-print premium (the
  backtest's stress cases are 2% and 5%);
- stops: the high-based backtest decision vs recorded asks crossing entry x (1 + SL);
- exit: the close print vs the recorded ask at the last snapshot at or before ``--exit``;
- P&L per lot in points, gross of charges, backtest vs recorded.

    uv run python -m ai_automator.backtest.zero_dte_check --recordings data/recordings/vm
"""

from __future__ import annotations

import argparse
from datetime import time
from pathlib import Path

import pandas as pd

from ai_automator.backtest.ohlc_straddle import Fills, Variant, load, pick_strikes, run_symbol

CHECKED = [
    Variant("strangle 0.5EM SL50", sl=0.50, strangle_em=0.5),
    Variant("straddle SL30", sl=0.30),
]


def load_recorded_day(day_dir: Path) -> pd.DataFrame | None:
    path = day_dir / "option_chains.parquet"
    if not path.exists():
        return None
    cols = [
        "underlying",
        "timestamp",
        "expiry",
        "strike",
        "option_type",
        "bid",
        "ask",
        "ltp",
        "spot_price",
    ]
    d = pd.read_parquet(path)
    d = d[[c for c in [*cols, "lot_size"] if c in d.columns]]
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    if d["timestamp"].dt.tz is None:
        d["timestamp"] = d["timestamp"].dt.tz_localize("Asia/Kolkata")
    else:
        d["timestamp"] = d["timestamp"].dt.tz_convert("Asia/Kolkata")
    d["expiry"] = pd.to_datetime(d["expiry"])
    return d


def _quote(snap: pd.DataFrame, ot: str, k: float):
    r = snap[(snap.option_type == ot) & (snap.strike == k)]
    if r.empty:
        return None
    r = r.iloc[0]
    if r.bid <= 0 or r.ask <= 0 or r.ask < r.bid:
        return None
    return float(r.bid), float(r.ask)


def check_day(
    rec: pd.DataFrame,
    bhav: pd.DataFrame,
    symbol: str,
    v: Variant,
    entry_after: time,
    exit_by: time,
) -> dict | None:
    """One expiry day for one symbol, or None if the day can't be compared."""
    day = pd.Timestamp(rec.timestamp.iloc[0].date())
    b = bhav[(bhav.symbol == symbol) & (bhav.date == day)]
    if b.empty:
        return None
    bt = run_symbol(b, v, Fills())
    # only one day of bhavcopy is passed, so run_symbol's trading-day DTE is always 0 here:
    # an expiry day is one whose nearest expiry is that same date
    if not bt or pd.Timestamp(bt[0]["expiry"]) != day:
        return None  # not an expiry day for this symbol, or no usable open prints
    t = bt[0]
    r = rec[(rec.underlying == symbol) & (rec.expiry == t["expiry"])]
    times = sorted(r.timestamp.unique())
    entry_ts = [x for x in times if x.time() >= entry_after]
    exit_ts = [x for x in times if x.time() <= exit_by]
    if not entry_ts or not exit_ts:
        return None
    # first snapshot at/after the entry time where every short leg has a two-sided quote
    shorts = [(ot, k) for ot, k, sgn in t["legs"] if sgn < 0]
    entry = None
    for ts in entry_ts[:3]:
        snap = r[r.timestamp == ts]
        q = {leg: _quote(snap, *leg) for leg in shorts}
        if all(q.values()):
            entry = (ts, snap, q)
            break
    if entry is None:
        return None
    ts0, snap0, q0 = entry
    bo = b[b.expiry == t["expiry"]].set_index(["option_type", "strike"])
    opens = {leg: float(bo.loc[leg, "open"]) for leg in shorts}
    open_prem = sum(opens.values())
    bid_prem = sum(bid for bid, _ in q0.values())
    mid_prem = sum((bid + ask) / 2 for bid, ask in q0.values())

    # the strikes a live run would pick from the recorded mids at the entry snapshot
    mids = snap0.assign(mid=(snap0.bid + snap0.ask) / 2)
    mids = mids[(mids.bid > 0) & (mids.ask > 0)]
    live = pick_strikes(
        mids[mids.option_type == "CE"].set_index("strike")["mid"],
        mids[mids.option_type == "PE"].set_index("strike")["mid"],
        v.strangle_em,
        v.wing_em,
    )
    live_shorts = sorted((ot, k) for ot, k, sgn in live[2] if sgn < 0) if live else None

    # recorded per-leg stops and exit, from the bid actually received
    later = [x for x in times if ts0 < x <= exit_ts[-1]]
    rec_pts, rec_stops, bt_stops = 0.0, 0, 0
    for leg in shorts:
        bid0 = q0[leg][0]
        level = bid0 * (1 + v.sl) if v.sl is not None else None
        exit_px = None
        for ts in later:
            q = _quote(r[r.timestamp == ts], *leg)
            if q and level is not None and q[1] >= level:
                exit_px, rec_stops = q[1], rec_stops + 1
                break
        if exit_px is None:
            q = _quote(r[r.timestamp == exit_ts[-1]], *leg)
            exit_px = q[1] if q else float(bo.loc[leg, "close"])
        rec_pts += bid0 - exit_px
        if v.sl is not None and bo.loc[leg, "high"] >= opens[leg] * (1 + v.sl):
            bt_stops += 1
    return dict(
        date=day.date(),
        symbol=symbol,
        variant=v.label,
        strikes=" ".join(f"{int(k)}{ot}" for ot, k in shorts),
        live_strikes_same=live_shorts == sorted(shorts),
        entry_time=ts0.strftime("%H:%M:%S"),
        open_prem=round(open_prem, 2),
        rec_bid_prem=round(bid_prem, 2),
        rec_mid_prem=round(mid_prem, 2),
        entry_gap_pct=round(100 * (open_prem - bid_prem) / open_prem, 2),
        mid_gap_pct=round(100 * (open_prem - mid_prem) / open_prem, 2),
        bt_stops=bt_stops,
        rec_stops=rec_stops,
        bt_pts=round(t["pnl_pts"], 2),
        rec_pts=round(rec_pts, 2),
        lot=t["lot"],
    )


def score_recorded_straddle(
    rec: pd.DataFrame,
    symbol: str = "NIFTY",
    sl: float = 0.30,
    entry_after: time = time(9, 20),
    exit_by: time = time(15, 15),
    stop_slip: float = 0.02,
) -> dict | None:
    """The expiry-day short straddle scored on one recorded day alone (no bhavcopy).

    Shadow book EXPIRY_STRADDLE (docs/shadow-books.md), the rule the 1-minute re-test found
    consistent but weak (docs/strategy-review-intraday-2026-12-05.md): on the symbol's expiry
    day, sell the ATM straddle (parity on recorded mids) at the bids of the first snapshot at or
    after ``entry_after``. A leg whose ask reaches bid x (1 + sl) at a later snapshot is stopped
    at that level plus ``stop_slip`` (a broker stop order sits there; the snapshot's own ask is
    up to 5 minutes later and overshoots, about 2x the loss on 2026-12-01 vs 1-min data);
    otherwise it is bought back at its ask at the last snapshot at or before ``exit_by``.
    Gross of charges. 5-minute snapshots miss short spikes that would have hit a stop."""
    day = rec.timestamp.iloc[0].date()
    r = rec[(rec.underlying == symbol) & (rec.expiry.dt.date == day)]
    if r.empty:
        return None  # not this symbol's expiry day
    times = sorted(r.timestamp.unique())
    entry_ts = [x for x in times if x.time() >= entry_after][:3]
    exit_ts = [x for x in times if x.time() <= exit_by]
    entry = None
    for ts in entry_ts:
        snap = r[(r.timestamp == ts) & (r.bid > 0) & (r.ask >= r.bid)]
        mid = snap.assign(mid=(snap.bid + snap.ask) / 2)
        picked = pick_strikes(
            mid[mid.option_type == "CE"].set_index("strike")["mid"],
            mid[mid.option_type == "PE"].set_index("strike")["mid"],
            0.0,
            0.0,
        )
        if picked is None:
            continue
        k = picked[2][0][1]
        q = {ot: _quote(snap, ot, k) for ot in ("CE", "PE")}
        if all(q.values()):
            entry = (ts, k, q)
            break
    if entry is None or not exit_ts or exit_ts[-1] <= entry[0]:
        return None
    ts0, k, q0 = entry
    later = [x for x in times if ts0 < x <= exit_ts[-1]]
    pts, stops = 0.0, 0
    for ot in ("CE", "PE"):
        bid0, last_ask = q0[ot][0], q0[ot][1]
        exit_px = None
        for ts in later:
            q = _quote(r[r.timestamp == ts], ot, k)
            if q is None:
                continue
            last_ask = q[1]
            if q[1] >= bid0 * (1 + sl):
                exit_px, stops = bid0 * (1 + sl) * (1 + stop_slip), stops + 1
                break
        pts += bid0 - (exit_px if exit_px is not None else last_ask)
    lots = r.lot_size.dropna() if "lot_size" in r.columns else pd.Series(dtype=float)
    lot = int(lots.iloc[0]) if len(lots) else 0
    return dict(
        date=day,
        symbol=symbol,
        strike=k,
        entry_time=ts0.strftime("%H:%M:%S"),
        credit=round(sum(q[0] for q in q0.values()), 2),
        pts=round(pts, 2),
        stops=stops,
        lot=lot,
        pnl_inr=round(pts * lot, 2),
    )


def summary(df: pd.DataFrame) -> str:
    if df.empty:
        return "No comparable expiry days yet."
    lines = []
    for (sym, var), g in df.groupby(["symbol", "variant"]):
        lines.append(
            f"{sym} {var}: {len(g)} expiry days | entry gap vs open print: median "
            f"{g.entry_gap_pct.median():+.1f}%, mean {g.entry_gap_pct.mean():+.1f}% "
            f"(mid {g.mid_gap_pct.median():+.1f}%) | "
            f"same strikes live {g.live_strikes_same.mean():.0%}"
            f" | stops bt {g.bt_stops.sum()} vs recorded {g.rec_stops.sum()} | "
            f"P&L pts/lot bt {g.bt_pts.sum():+.1f} vs recorded {g.rec_pts.sum():+.1f} "
            f"(INR {(g.bt_pts * g.lot).sum():+,.0f} vs {(g.rec_pts * g.lot).sum():+,.0f}, gross)"
        )
    lines.append(
        "Read: the backtest's stress cases are a 2% entry gap (edge about two-thirds left) and "
        "5% (edge mostly gone). Positive gap = real sellers got less than the open print. "
        "Recorded stops use 5-min snapshots, so they miss short spikes the day high catches."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--recordings",
        default="data/recordings/vm",
        help="directory of <date>/option_chains.parquet",
    )
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--start", default="2026-12-01")
    ap.add_argument("--entry", default="09:15", help="first snapshot at/after this time (HH:MM)")
    ap.add_argument("--exit", default="15:20", help="last snapshot at/before this time (HH:MM)")
    ap.add_argument("--csv", help="write the per-day rows here")
    args = ap.parse_args(argv)
    symbols = args.symbols.split(",")
    entry_after = time.fromisoformat(args.entry)
    exit_by = time.fromisoformat(args.exit)
    bhav = load(symbols)
    bhav = bhav[bhav.date >= args.start]
    rows = []
    for day_dir in sorted(Path(args.recordings).glob("20*")):
        if day_dir.name < args.start:
            continue
        rec = load_recorded_day(day_dir)
        if rec is None or rec.empty:
            continue
        for sym in symbols:
            for v in CHECKED:
                row = check_day(rec, bhav, sym, v, entry_after, exit_by)
                if row:
                    rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        print(df.drop(columns=["lot"]).to_string(index=False))
    print(summary(df))
    if args.csv and not df.empty:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
