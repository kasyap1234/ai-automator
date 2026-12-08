"""Weekly far-OTM naked strangle (community 'Friday 5-delta strangle'), daily closes.

See docs/strategy-review-round3-2026-12-05.md.

Enter at the close when the nearest expiry is ENTRY_TDTE trading days away; sell the CE/PE
whose strikes are k x the ATM straddle beyond spot (2.0 ~ 5-delta, 1.5 ~ 10-delta).
Stop: at a daily close, cost to close >= m x credit (closes only - intraday overshoot is not
modelled). Otherwise settle at intrinsic on the expiry-day spot close.
Held legs with no trade that day keep their last traded price (stale), floored at intrinsic.

    uv run python -m ai_automator.backtest.far_strangle NIFTY,BANKNIFTY <stop_slip> <entry_haircut>
    env: SIDES=CE,PE (or one side), WING=<straddle-widths beyond spot for long wings, 0 = none>
"""

import os
import sys

import numpy as np
import pandas as pd

from ai_automator.backtest.ohlc_straddle import PERIODS, load, nearest_strike
from ai_automator.execution.costs import compute_leg_charges_inr
from ai_automator.execution_models import OrderSide

H = 0.004
SLIP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05  # extra on stop fills (gap risk)
EH = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0  # extra entry haircut


def spot_series(d):
    """Spot per date from ATM parity on closes of the nearest expiry."""
    out = {}
    for day, g in d.groupby("date"):
        e = g[g.expiry >= day].expiry.min()
        c = g[(g.expiry == e) & (g.volume > 0) & (g.close > 0)]
        ce = c[c.option_type == "CE"].set_index("strike").close
        pe = c[c.option_type == "PE"].set_index("strike").close
        com = ce.index.intersection(pe.index)
        if len(com) < 3:
            continue
        k = (ce[com] - pe[com]).abs().idxmin()
        out[day] = (k + ce[k] - pe[k], ce[k] + pe[k], e)
    return out


def run(d, sym, k_em, stop_m, entry_tdte):
    spots = spot_series(d)
    dates = np.array(sorted(spots))
    by = dict(tuple(d.groupby("date")))
    trades = []
    busy_until = None
    for i, day in enumerate(dates):
        spot, straddle, exp = spots[day]
        tdte = int(((dates > day) & (dates <= exp)).sum())
        if tdte != entry_tdte or (busy_until is not None and day <= busy_until):
            continue
        g = by[day]
        c = g[(g.expiry == exp) & (g.volume > 0) & (g.close > 0)]
        kc = nearest_strike(c[c.option_type == "CE"].strike, spot + k_em * straddle, True)
        kp = nearest_strike(c[c.option_type == "PE"].strike, spot - k_em * straddle, False)
        if kc is None or kp is None:
            continue
        legs = {}
        sides = os.environ.get("SIDES", "CE,PE").split(",")
        for ot, kk in [x for x in (("CE", kc), ("PE", kp)) if x[0] in sides]:
            r = c[(c.option_type == ot) & (c.strike == kk)].iloc[0]
            legs[(ot, kk)] = float(r.close)
        wing_m = float(os.environ.get("WING", "0"))
        wings = {}
        if wing_m:
            wc = nearest_strike(c[c.option_type == "CE"].strike, spot + wing_m * straddle, True)
            wp = nearest_strike(c[c.option_type == "PE"].strike, spot - wing_m * straddle, False)
            if wc is None or wp is None or wc <= kc or wp >= kp:
                continue
            for ot, kk in (("CE", wc), ("PE", wp)):
                if ot not in sides:
                    continue
                r = c[(c.option_type == ot) & (c.strike == kk)].iloc[0]
                wings[(ot, kk)] = float(r.close)
        lot = int(c.lot_size.iloc[0])
        credit = sum(legs.values()) * (1 - H - EH) - sum(wings.values()) * (1 + H)
        width = (
            max([wc - kc if "CE" in sides else 0, kp - wp if "PE" in sides else 0]) if wing_m else 0
        )
        rr = credit / (width - credit) if wing_m and width > credit else None
        last = dict(legs)
        wlast = dict(wings)
        exit_cost, reason = None, "EXPIRY"
        for day2 in dates[i + 1 :]:
            if day2 > exp:
                break
            s2 = spots[day2][0] if day2 in spots else None
            g2 = by[day2]
            for ot, kk in legs:
                m = g2[(g2.expiry == exp) & (g2.option_type == ot) & (g2.strike == kk)]
                if not m.empty and m.iloc[0].volume > 0 and m.iloc[0].close > 0:
                    last[(ot, kk)] = float(m.iloc[0].close)
                if s2 is not None:
                    intr = max(0.0, s2 - kk) if ot == "CE" else max(0.0, kk - s2)
                    last[(ot, kk)] = max(last[(ot, kk)], intr)
            for ot, kk in wings:
                m = g2[(g2.expiry == exp) & (g2.option_type == ot) & (g2.strike == kk)]
                if not m.empty and m.iloc[0].volume > 0 and m.iloc[0].close > 0:
                    wlast[(ot, kk)] = float(m.iloc[0].close)
                if s2 is not None:
                    intr = max(0.0, s2 - kk) if ot == "CE" else max(0.0, kk - s2)
                    wlast[(ot, kk)] = max(wlast[(ot, kk)], intr)
            if day2 == exp:
                # settle at intrinsic on the expiry spot close
                exit_cost = (
                    sum((max(0.0, s2 - kk) if ot == "CE" else max(0.0, kk - s2)) for ot, kk in legs)
                    if s2 is not None
                    else sum(last.values())
                )
                exit_cost -= (
                    sum(
                        (max(0.0, s2 - kk) if ot == "CE" else max(0.0, kk - s2)) for ot, kk in wings
                    )
                    if s2 is not None
                    else sum(wlast.values())
                )
                break
            cost = sum(last.values()) * (1 + H) - sum(wlast.values()) * (1 - H)
            if stop_m and cost >= stop_m * credit:
                exit_cost, reason = cost * (1 + SLIP), "STOP"
                busy_until = day2
                break
        if exit_cost is None:
            continue
        busy_until = exp
        charges = sum(compute_leg_charges_inr(OrderSide.SELL, p, lot) for p in legs.values())
        charges += sum(compute_leg_charges_inr(OrderSide.BUY, exit_cost / 2, lot) for _ in legs)
        # wings: bought at entry, sold at exit (charges before the P&L, so WING variants pay)
        charges += sum(
            compute_leg_charges_inr(OrderSide.BUY, p, lot)
            + compute_leg_charges_inr(OrderSide.SELL, p, lot)
            for p in wings.values()
        )
        pnl = (credit - exit_cost) * lot - charges
        margin = 0.12 * spot * lot if not wing_m else max(width * lot * 1.1, 1.0)
        trades.append(
            dict(
                date=day,
                symbol=sym,
                credit=credit,
                exit=exit_cost,
                reason=reason,
                pnl=pnl,
                ret=pnl / margin,
                credit_bps=credit / spot * 1e4,
                rr=rr,
            )
        )
    return trades


def summarize(t, label):
    row = [label]
    for _, a, b in PERIODS:
        x = t[(t.date >= a) & (t.date <= b)]
        if x.empty:
            row.append("-")
            continue
        yrs = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
        per = x.groupby("date").ret.mean()
        eq = per.cumsum()
        yearly = per.groupby(per.index.year).sum()
        row.append(
            f"{per.sum() / yrs * 100:+.1f} (DD {(eq.cummax() - eq).max() * 100:.0f}%, "
            f"n={len(x)}, win {100 * (x.pnl > 0).mean():.0f}%, "
            f"stop {100 * (x.reason == 'STOP').mean():.0f}%, "
            f"worst {x.ret.min() * 100:.0f}%, +yrs {int((yearly > 0).sum())}/{len(yearly)})"
        )
    print(" | ".join(row), flush=True)


if __name__ == "__main__":
    syms = sys.argv[1].split(",") if len(sys.argv) > 1 else ["NIFTY", "BANKNIFTY"]
    d = load(syms)
    print(f"stop slip {SLIP:.0%}; return on 12%-notional margin, %/yr")
    print(f"entry haircut {EH:.0%}")
    for k_em, stop_m, tdte in [(2.0, 3, 2)]:
        tr = []
        for s in syms:
            tr += run(d[d.symbol == s], s, k_em, stop_m, tdte)
        t = pd.DataFrame(tr)
        summarize(
            t, f"k={k_em} stop={stop_m}x entry tdte={tdte} wing={os.environ.get('WING', '0')}"
        )
        if "rr" in t and t.rr.notna().any():
            print(
                "   R:R median",
                round(t.rr.median(), 3),
                "share >= 0.10:",
                round((t.rr >= 0.10).mean(), 2),
            )
