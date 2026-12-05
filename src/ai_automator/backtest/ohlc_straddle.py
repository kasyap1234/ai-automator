"""Intraday short straddles/strangles from daily bhavcopy OHLC.

See docs/strategy-review-0dte-2026-12-05.md.

Sell the ATM straddle (or a strangle) on the nearest expiry at the 09:15 open print and buy it
back at the close print. Each short leg has its own stop at +``sl`` of its entry, judged on
that leg's day high. Per-leg fixed stops with no re-entry are path independent, so daily OHLC
is enough. Optional long wings are bought at the open and sold at the close.

Overnight mode sells the ATM straddle at the close and buys it back at the next open print.

    uv run python -m ai_automator.backtest.ohlc_straddle [--haircut 0.02 --slip 0.05]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ai_automator.execution.costs import compute_leg_charges_inr
from ai_automator.execution_models import OrderSide

DATA_DIR = Path("data/nse_bhavcopy")
DATASETS = ("fo_daily_old.parquet", "fo_daily.parquet")
MARGIN_PCT = 0.12  # naked straddle margin as a share of notional (SPAN + ELM + 0DTE ELM)

PERIODS = [
    ("2010-19", "2010-01-01", "2019-12-31"),
    ("2020-Jul24", "2020-01-01", "2024-07-31"),
    ("Jul24-Nov26", "2024-08-01", "2026-11-30"),
    ("Nov24-Nov26", "2024-11-20", "2026-11-30"),
]


@dataclass(frozen=True)
class Fills:
    half_spread: float = 0.004  # normal fills
    slip: float = 0.02  # extra on stop fills
    haircut: float = 0.0  # extra haircut on the short entry print (open-print stress)


@dataclass(frozen=True)
class Variant:
    label: str
    mode: str = "intraday"  # or "overnight"
    sl: float | None = 0.5  # per-leg stop as a fraction of entry; None = no stop
    dte: frozenset[int] | None = frozenset({0})  # trading days to expiry; None = every day
    strangle_em: float = 0.0  # short strikes this many straddle-widths from spot (0 = ATM)
    wing_em: float = 0.0  # long wings this many straddle-widths from spot (0 = none)


VARIANTS = [
    Variant("0DTE straddle no stop", sl=None),
    Variant("0DTE straddle SL25", sl=0.25),
    Variant("0DTE straddle SL30", sl=0.30),
    Variant("0DTE straddle SL50", sl=0.50),
    Variant("0DTE strangle 0.5EM SL30", sl=0.30, strangle_em=0.5),
    Variant("0DTE strangle 0.5EM SL50", sl=0.50, strangle_em=0.5),
    Variant("0DTE strangle 1EM SL50", sl=0.50, strangle_em=1.0),
    Variant("0DTE strangle 0.5EM SL50 wings 3EM", sl=0.50, strangle_em=0.5, wing_em=3.0),
    Variant("1DTE straddle SL30", sl=0.30, dte=frozenset({1})),
    Variant("every day straddle SL30", sl=0.30, dte=None),
    Variant("overnight straddle", mode="overnight", sl=None, dte=None),
    Variant("overnight straddle into expiry day", mode="overnight", sl=None, dte=frozenset({1})),
]


def load(symbols: list[str], data_dir: Path = DATA_DIR) -> pd.DataFrame:
    cols = [
        "date",
        "symbol",
        "inst",
        "expiry",
        "strike",
        "option_type",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "lot_size",
    ]
    parts = []
    for name in DATASETS:
        path = data_dir / name
        if path.exists():
            d = pd.read_parquet(path, columns=cols)
            parts.append(d[d.symbol.isin(symbols) & d.inst.isin(["IDO", "IO"])])
    d = pd.concat(parts)
    d["date"] = pd.to_datetime(d["date"])
    d["expiry"] = pd.to_datetime(d["expiry"])
    return d.drop_duplicates(["date", "symbol", "expiry", "strike", "option_type"], keep="last")


def short_leg_intraday(
    entry: float, high: float, close: float, sl: float | None, fills: Fills
) -> tuple[float, float, bool]:
    """(entry fill, exit fill, stopped) for one short leg sold at ``entry``."""
    e_fill = entry * (1 - fills.half_spread - fills.haircut)
    if sl is not None and high >= entry * (1 + sl):
        return e_fill, entry * (1 + sl) * (1 + fills.slip), True
    return e_fill, close * (1 + fills.half_spread), False


def nearest_strike(strikes, target: float, above: bool) -> float | None:
    s = np.asarray(sorted(strikes))
    c = s[s >= target] if above else s[s <= target]
    if len(c) == 0:
        return None
    return float(c[0] if above else c[-1])


def pick_strikes(ce: pd.Series, pe: pd.Series, strangle_em: float, wing_em: float):
    """Strikes from entry prices by strike (CE and PE Series indexed by strike).

    Returns (spot, straddle, legs) with legs [(type, strike, -1 short / +1 long)], or None.
    ATM is the strike where the CE and PE prices are closest (parity)."""
    common = ce.index.intersection(pe.index)
    if len(common) < 3:
        return None
    k = float((ce.loc[common] - pe.loc[common]).abs().idxmin())
    straddle = float(ce.at[k] + pe.at[k])
    spot = k + float(ce.at[k] - pe.at[k])
    if straddle <= 0 or straddle > 0.1 * spot:
        return None
    kc = kp = k
    if strangle_em:
        kc = nearest_strike(ce.index, spot + strangle_em * straddle, above=True)
        kp = nearest_strike(pe.index, spot - strangle_em * straddle, above=False)
        if kc is None or kp is None:
            return None
    legs = [("CE", kc, -1), ("PE", kp, -1)]
    if wing_em:
        wc = nearest_strike(ce.index, spot + wing_em * straddle, above=True)
        wp = nearest_strike(pe.index, spot - wing_em * straddle, above=False)
        if wc is None or wp is None or wc <= kc or wp >= kp:
            return None
        legs += [("CE", wc, +1), ("PE", wp, +1)]
    return spot, straddle, legs


def run_symbol(d: pd.DataFrame, v: Variant, fills: Fills = Fills()) -> list[dict]:
    """Trades for one symbol's rows of the bhavcopy dataset."""
    h = fills.half_spread
    out = []
    dates = np.array(sorted(d.date.unique()))
    nxt = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    by_date = dict(tuple(d.groupby("date")))
    px_col = "open" if v.mode == "intraday" else "close"
    for day in dates:
        g = by_date[day]
        exps = sorted(e for e in g.expiry.unique() if e >= day)
        if not exps:
            continue
        exp = exps[0]
        tdte = int(((dates > day) & (dates <= exp)).sum())
        if v.dte is not None and tdte not in v.dte:
            continue
        c = g[(g.expiry == exp) & (g.volume > 0) & (g[px_col] > 0)]
        ce = c[c.option_type == "CE"].set_index("strike")
        pe = c[c.option_type == "PE"].set_index("strike")
        picked = pick_strikes(ce[px_col], pe[px_col], v.strangle_em, v.wing_em)
        if picked is None:
            continue
        spot, straddle, legs = picked
        lot = int(ce["lot_size"].iloc[0])
        pnl_pts = charges = 0.0
        stopped = 0
        ok = True
        for ot, k, sgn in legs:
            r = (ce if ot == "CE" else pe).loc[k]
            entry = float(r[px_col])
            if v.mode == "intraday":
                if not (r.low - 1e-9 <= entry <= r.high + 1e-9):
                    ok = False
                    break
                if sgn < 0:
                    e_fill, x_fill, hit = short_leg_intraday(entry, r.high, r.close, v.sl, fills)
                    stopped += hit
                    pnl_pts += e_fill - x_fill
                    charges += compute_leg_charges_inr(OrderSide.SELL, e_fill, lot)
                    charges += compute_leg_charges_inr(OrderSide.BUY, x_fill, lot)
                else:
                    e_fill, x_fill = entry * (1 + h), float(r.close) * (1 - h)
                    pnl_pts += x_fill - e_fill
                    charges += compute_leg_charges_inr(OrderSide.BUY, e_fill, lot)
                    charges += compute_leg_charges_inr(OrderSide.SELL, x_fill, lot)
            else:
                nd = nxt.get(day)
                if nd is None or nd > exp:
                    ok = False
                    break
                ng = by_date[nd]
                m = ng[(ng.expiry == exp) & (ng.strike == k) & (ng.option_type == ot)]
                if m.empty or m.iloc[0].open <= 0 or m.iloc[0].volume <= 0:
                    ok = False
                    break
                e_fill = entry * (1 - h - fills.haircut)
                x_fill = float(m.iloc[0].open) * (1 + h)
                pnl_pts += e_fill - x_fill
                charges += compute_leg_charges_inr(OrderSide.SELL, e_fill, lot)
                charges += compute_leg_charges_inr(OrderSide.BUY, x_fill, lot)
        if not ok:
            continue
        pnl = pnl_pts * lot - charges
        margin = MARGIN_PCT * spot * lot
        out.append(
            dict(
                date=day,
                expiry=exp,
                tdte=tdte,
                spot=spot,
                straddle=straddle,
                legs=legs,
                lot=lot,
                pnl_pts=pnl_pts,
                charges=charges,
                pnl=pnl,
                margin=margin,
                ret=pnl / margin,
                stopped=stopped,
            )
        )
    return out


def run(d: pd.DataFrame, symbols: list[str], v: Variant, fills: Fills = Fills()) -> pd.DataFrame:
    trades = []
    for s in symbols:
        trades += [dict(t, symbol=s) for t in run_symbol(d[d.symbol == s], v, fills)]
    return pd.DataFrame(trades)


def summarize(t: pd.DataFrame, label: str) -> str:
    """One table row: return on margin %/yr per period, one margin unit per trading day."""
    row = [label]
    for _, a, b in PERIODS:
        x = t[(t.date >= a) & (t.date <= b)] if not t.empty else t
        if x.empty:
            row.append("-")
            continue
        yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
        per_day = x.groupby("date").ret.mean()
        eq = per_day.cumsum()
        dd = (eq.cummax() - eq).max()
        yearly = per_day.groupby(per_day.index.year).sum()
        row.append(
            f"{per_day.sum() / yrs * 100:+.1f} (DD {dd * 100:.0f}%, n={len(x)}, "
            f"win {100 * (x.pnl > 0).mean():.0f}%, +yrs {int((yearly > 0).sum())}/{len(yearly)})"
        )
    return " | ".join(row)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY")
    ap.add_argument("--haircut", type=float, default=0.0)
    ap.add_argument("--slip", type=float, default=0.02)
    ap.add_argument("--only", help="run only variants whose label contains this text")
    args = ap.parse_args(argv)
    symbols = args.symbols.split(",")
    fills = Fills(slip=args.slip, haircut=args.haircut)
    d = load(symbols)
    print("variant | " + " | ".join(p[0] for p in PERIODS), flush=True)
    for v in VARIANTS:
        if args.only and args.only not in v.label:
            continue
        print(summarize(run(d, symbols, v, fills), v.label), flush=True)


if __name__ == "__main__":
    main()
