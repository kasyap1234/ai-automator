"""Live vs backtest: replay the live window in the daily backtest and match trade by trade.

The live daemon logs every positional alert in `tracked_advisories` (state.db): strikes and
bid/ask at the alert, lots, exit reason and P&L from leg bid/ask at the exit alert (before
charges). This runs the daily bhavcopy backtest over the same dates with the live settings
(rules_symbols, rules_strategies, crash cap, intraday stops "anchored" because live stops
credit structures intraday) and pairs trades on (entry date, index, strategy).

Known, expected differences: live decides at the 15:15 slot on live bid/ask and the bars up
to 15:15 (entry alerts after the 15:22 wall-clock cutoff are suppressed); the backtest's
"15:15" is the bhavcopy close, i.e. the full session, with a modelled spread.
Both start flat on `start`, so positions opened earlier are ignored.
"""

from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

LIVE_REASON = {
    "SL_HIT": "STOP",
    "TRAIL_STOP_HIT": "STOP",
    "PREMIUM_STOP": "STOP",
    "TARGET_HIT": "TARGET",
    "PREMIUM_TARGET": "TARGET",
    "SWING_TIME_EXIT": "TIME",
}
BT_REASON = {
    "STOP": "STOP",
    "STOP_INTRADAY": "STOP",
    "TARGET": "TARGET",
    "TIME_EXPIRY": "TIME",
    "TIME_MAX_HOLD": "TIME",
    "END_OF_TEST": "OPEN",
}


@dataclass
class Row:
    entry_date: str
    underlying: str
    strategy: str
    match: str  # BOTH | LIVE_ONLY | BACKTEST_ONLY
    live_shorts: str = ""
    bt_shorts: str = ""
    live_lots: int | None = None
    bt_lots: int | None = None
    live_credit: float | None = None  # per unit: +credit received / -debit paid
    bt_credit: float | None = None
    live_exit: str = ""  # STOP | TARGET | TIME | OPEN, with date
    bt_exit: str = ""
    live_pnl: float | None = None  # gross INR, before charges
    bt_pnl: float | None = None
    live_pnl_per_lot: float | None = None
    bt_pnl_per_lot: float | None = None


def _shorts(legs: list[tuple[str, str, float]]) -> str:
    return " ".join(
        f"{k:g}{ot}" for side, ot, k in sorted(legs, key=lambda x: x[2]) if side == "SELL"
    )


def load_live(db: Path, start: date, end: date, strategies: set[str]) -> list[dict]:
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM tracked_advisories WHERE verdict_label = 'TAKE_TRADE' "
        "AND trading_date >= ? AND trading_date <= ? ORDER BY created_at",
        (start.isoformat(), end.isoformat()),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows if r["strategy"] in strategies]


def _live_credit(legs: list[dict]) -> float | None:
    from ai_automator.interfaces.telegram import entry_cash_per_unit

    return entry_cash_per_unit(legs)


def match(live: list[dict], bt_trades: list) -> list[Row]:
    """Pair live advisories and backtest trades on (entry date, index, strategy), in order."""
    pool: dict[tuple[str, str, str], list] = {}
    for t in bt_trades:
        d = (t.entry_date or t.trading_date).isoformat()
        pool.setdefault((d, t.underlying, t.strategy), []).append(t)
    rows: list[Row] = []
    for a in live:
        key = (a["trading_date"], a["underlying"], a["strategy"])
        legs = json.loads(a.get("legs_json") or "[]")
        lots = int(a.get("approved_lots") or 0)
        status = (
            "OPEN"
            if a.get("status") == "OPEN"
            else LIVE_REASON.get(a["exit_reason"], a["exit_reason"])
        )
        closed = (a.get("closed_at") or "")[:10]
        pnl = a.get("est_pnl_inr")
        r = Row(
            entry_date=key[0],
            underlying=key[1],
            strategy=key[2],
            match="LIVE_ONLY",
            live_shorts=_shorts(
                [(lg["side"], lg["option_type"], float(lg["strike"])) for lg in legs]
            ),
            live_lots=lots,
            live_credit=_live_credit(legs),
            live_exit=status if status == "OPEN" else f"{status} {closed}",
            live_pnl=pnl,
            live_pnl_per_lot=round(pnl / lots) if pnl is not None and lots else None,
        )
        cands = pool.get(key)
        if cands:
            t = cands.pop(0)
            _fill_bt(r, t)
            r.match = "BOTH"
        rows.append(r)
    for cands in pool.values():
        for t in cands:
            d = (t.entry_date or t.trading_date).isoformat()
            r = Row(
                entry_date=d, underlying=t.underlying, strategy=t.strategy, match="BACKTEST_ONLY"
            )
            _fill_bt(r, t)
            rows.append(r)
    rows.sort(key=lambda r: (r.entry_date, r.underlying, r.strategy))
    return rows


def _fill_bt(r: Row, t) -> None:
    reason = BT_REASON.get(t.exit_reason, t.exit_reason)
    r.bt_shorts = _shorts([(side, ot, k) for side, ot, k, _e, _p in t.legs])
    r.bt_lots = t.lots
    r.bt_credit = round(-t.entry_credit_or_debit, 2)
    r.bt_exit = "OPEN" if reason == "OPEN" else f"{reason} {t.trading_date.isoformat()}"
    if reason != "OPEN":
        r.bt_pnl = round(t.gross_pnl_inr)
        r.bt_pnl_per_lot = round(t.gross_pnl_inr / t.lots) if t.lots else None


def run_backtest(config_path: str, dataset: str, start: date, end: date):
    from ai_automator.backtest.daily_market import DailyMarket
    from ai_automator.backtest.engine import EngineConfig, run_playbook_backtest
    from ai_automator.config import load_config
    from ai_automator.strategies.playbook import PlaybookParams

    cfg = load_config(config_path)
    params = PlaybookParams(enabled=tuple(cfg.runtime.rules_strategies))
    mkt = DailyMarket(dataset, symbols=list(cfg.runtime.rules_symbols))
    days = [d for d in mkt.trading_days if start <= d <= end]
    if not days:
        raise SystemExit(f"No bhavcopy days between {start} and {end} in {dataset}")
    ec = EngineConfig(name="live-compare", risk=cfg.risk, params=params, intraday_stops="anchored")
    return cfg, days, run_playbook_backtest(mkt, cfg, ec, days=days)


def summarize(rows: list[Row]) -> str:
    def n(m: str) -> int:
        return sum(r.match == m for r in rows)

    both = [r for r in rows if r.match == "BOTH"]
    closed = [r for r in both if r.live_pnl is not None and r.bt_pnl is not None]
    same_strikes = sum(r.live_shorts == r.bt_shorts for r in both)
    same_exit = sum(r.live_exit.split(" ")[0] == r.bt_exit.split(" ")[0] for r in both)
    lines = [
        f"Signals: {n('BOTH')} in both, {n('LIVE_ONLY')} live only, "
        f"{n('BACKTEST_ONLY')} backtest only.",
        f"Matched: same short strikes {same_strikes}/{len(both)}, "
        f"same exit type {same_exit}/{len(both)}.",
    ]
    if closed:
        lp = sum(r.live_pnl_per_lot or 0 for r in closed)
        bp = sum(r.bt_pnl_per_lot or 0 for r in closed)
        lc = [
            r.live_credit - r.bt_credit
            for r in both
            if r.live_credit is not None and r.bt_credit is not None
        ]
        lines.append(
            f"Closed in both ({len(closed)}): gross P&L per lot live INR {lp:+,.0f} vs backtest "
            f"INR {bp:+,.0f} (gap {lp - bp:+,.0f})."
        )
        if lc:
            lines.append(
                f"Entry credit per unit, live minus backtest: mean {sum(lc) / len(lc):+.2f}."
            )
    live_all = [r.live_pnl for r in rows if r.live_pnl is not None]
    bt_all = [r.bt_pnl for r in rows if r.bt_pnl is not None]
    lines.append(
        f"All closed trades, gross INR at actual lots: live {sum(live_all):+,.0f} "
        f"({len(live_all)}), backtest {sum(bt_all):+,.0f} ({len(bt_all)})."
    )
    return "\n".join(lines)


def table(rows: list[Row]) -> str:
    hdr = (
        f"{'entry':10} {'index':10} {'strategy':14} {'match':13} {'shorts live | bt':30} "
        f"{'credit live|bt':15} {'exit live | bt':34} {'P&L/lot live|bt':16}"
    )
    out = [hdr, "-" * len(hdr)]

    def f(x, fmt):
        return "-" if x is None else format(x, fmt)

    for r in rows:
        out.append(
            f"{r.entry_date:10} {r.underlying:10} {r.strategy:14} {r.match:13} "
            f"{(r.live_shorts or '-') + ' | ' + (r.bt_shorts or '-'):30} "
            f"{f(r.live_credit, '.1f') + '|' + f(r.bt_credit, '.1f'):15} "
            f"{(r.live_exit or '-') + ' | ' + (r.bt_exit or '-'):34} "
            f"{f(r.live_pnl_per_lot, '+.0f') + '|' + f(r.bt_pnl_per_lot, '+.0f'):16}"
        )
    return "\n".join(out)


def write_csv(rows: list[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(asdict(rows[0]).keys()) if rows else ["entry_date"])
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def compare(
    config_path: str, db: Path, dataset: str, start: date, end: date | None, out_csv: Path | None
) -> str:
    import pandas as pd

    if end is None:
        end = pd.read_parquet(dataset, columns=["date"])["date"].max()
    cfg, days, res = run_backtest(config_path, dataset, start, end)
    live = load_live(db, days[0], days[-1], set(cfg.runtime.rules_strategies))
    rows = match(live, res.trades)
    if out_csv is not None and rows:
        write_csv(rows, out_csv)
    head = (
        f"Live vs backtest, {days[0]} to {days[-1]} ({len(days)} sessions), "
        f"strategies {', '.join(cfg.runtime.rules_strategies)}.\n"
        "Backtest: bhavcopy close fills, intraday stops 'anchored'. P&L before charges.\n"
    )
    return head + summarize(rows) + "\n\n" + (table(rows) if rows else "No trades yet.")
