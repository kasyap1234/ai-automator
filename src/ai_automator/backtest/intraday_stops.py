"""Stress test: fire credit-structure stops intraday, as the live tracker does.

Covers credit spreads, condors and the naked short strangle (FAR_STRANGLE, premium stop
only).

The daily backtest sees only the 09:15 and 15:15 snapshots, but live
(`advisory_tracker.evaluate_live_alerts`) checks the short-strike breach and the premium stop
every 30 s. A spread that spikes through its stop at noon and recovers by the close is a loss
live and a win in the plain daily backtest. With `EngineConfig.intraday_stops` set, every day a
credit position is held (opened on an earlier day), the day's spot high/low decides whether a
live stop would have fired:

- "model": exit where the first stop fires on the path from the open to the day's adverse
  extreme (short-strike breach, or loss = premium_stop_mult x credit). Legs are priced with
  Black-Scholes at that spot, using each leg's implied vol from today's close.
- "anchored": like "model", but the triggered side is priced at the higher of its close IV
  and the IV implied by its short leg's day high at the day's adverse spot extreme (a short
  put peaks when spot bottoms), which captures the intraday vol spike that "model" misses.
- "worst": exit with the triggered side's legs at their actual worst print of the day (short
  leg at its high, long leg at its low; Black-Scholes at the extreme when untraded) and the
  other wing at Black-Scholes, capped at the spread's max loss. The two legs' extremes were
  not simultaneous, so this is a lower bound.

Profit targets stay on the twice-daily check (live may take some earlier), and the
first-trigger order ignores any up-then-down path inside the day.
"""

from __future__ import annotations

from datetime import date

from ai_automator.backtest.daily_market import bs_price, implied_vol
from ai_automator.execution_models import OptionType, OrderSide

# short_strangle (FAR_STRANGLE): premium stop only, no strike breach, no max-loss cap
CREDIT_STRUCTURES = {"iron_condor", "credit_spread", "short_strangle"}
_T_INTRADAY = 0.15  # days of life left at a midday trigger, beyond whole days to expiry
_T_CLOSE = 0.01  # matches DailyMarket's close-snapshot time to expiry


def _leg_vol(leg, close_px: float | None, close_spot: float, day: date) -> float:
    days = max((leg.expiry - day).days, 0)
    t = (days + _T_CLOSE) / 365.0
    call = leg.option_type == OptionType.CE
    iv = implied_vol(close_px, close_spot, leg.strike, t, call) if close_px else None
    return (iv or 20.0) / 100.0


def _model_px(leg, spot: float, vol: float, day: date) -> float:
    days = max((leg.expiry - day).days, 0)
    t = (days + _T_INTRADAY) / 365.0
    return max(0.05, bs_price(spot, leg.strike, t, vol, leg.option_type == OptionType.CE))


def _anchored_vols(legs, vols, prints, extreme: float, day: date, down: bool) -> list[float]:
    """Raise the triggered side's vol to the IV implied by its short leg's day high at the
    day's adverse spot extreme (a short put peaks at the low, a short call at the high)."""
    ot = OptionType.PE if down else OptionType.CE
    anchor = None
    for leg in legs:
        hi, _lo, _c, traded = prints.get(leg.symbol, (0.0, 0.0, 0.0, False))
        if leg.option_type == ot and leg.side == OrderSide.SELL and traded and hi > 0:
            t = (max((leg.expiry - day).days, 0) + _T_INTRADAY) / 365.0
            iv = implied_vol(hi, extreme, leg.strike, t, ot == OptionType.CE)
            if iv is not None:
                anchor = max(anchor or 0.0, iv / 100.0)
    if anchor is None:
        return list(vols)
    return [
        max(v, anchor) if leg.option_type == ot else v for leg, v in zip(legs, vols, strict=True)
    ]


def _value(legs, vols, spot: float, day: date) -> float:
    """Per-unit signed value to close at mid (+ve receives, -ve pays)."""
    total = 0.0
    for leg, v in zip(legs, vols, strict=True):
        px = _model_px(leg, spot, v, day)
        total += px if leg.side == OrderSide.BUY else -px
    return total


def _width(legs) -> float:
    """Max loss per unit of the defined-risk structure, before the credit."""
    by_type: dict[OptionType, list[float]] = {}
    for leg in legs:
        by_type.setdefault(leg.option_type, []).append(leg.strike)
    return max((max(k) - min(k) for k in by_type.values()), default=0.0)


def intraday_stop_prices(
    o,
    day: date,
    mode: str,
    spot_open: float,
    spot_high: float,
    spot_low: float,
    spot_close: float,
    prints: dict[str, tuple[float, float, float, bool]],
) -> dict[str, tuple[float, bool]] | None:
    """Exit price per leg symbol (mid, traded flag) if a live stop would have fired today.

    `o` is the engine's open position; `prints` maps contract symbol to the day's
    (high, low, close, traded) from the bhavcopy.
    """
    it = o.intent
    if it.structure not in CREDIT_STRUCTURES or o.net_entry >= 0:
        return None
    legs = o.pos.legs
    credit = -o.net_entry
    vols = [
        _leg_vol(leg, (prints.get(leg.symbol) or (0, 0, 0, False))[2], spot_close, day)
        for leg in legs
    ]
    stop_mult = it.premium_stop_mult

    def loss(spot: float, vv: list[float] = vols) -> float:
        return -(_value(legs, vv, spot, day) + credit)

    sides = []
    if any(leg.option_type == OptionType.PE and leg.side == OrderSide.SELL for leg in legs):
        sides.append(("low", spot_low, o.stop_low))
    if any(leg.option_type == OptionType.CE and leg.side == OrderSide.SELL for leg in legs):
        sides.append(("high", spot_high, o.stop_high))

    best: tuple[float, dict[str, tuple[float, bool]]] | None = None
    for side, extreme, strike_stop in sides:
        down = side == "low"
        sv = vols
        if mode == "anchored":
            sv = _anchored_vols(legs, vols, prints, extreme, day, down)
        spot_hit = strike_stop is not None and (
            extreme <= strike_stop if down else extreme >= strike_stop
        )
        prem_hit = stop_mult is not None and loss(extreme, sv) >= stop_mult * credit
        if not (spot_hit or prem_hit):
            continue
        if mode == "worst":
            out: dict[str, tuple[float, bool]] = {}
            for leg, v in zip(legs, vols, strict=True):
                hi, lo, _c, traded = prints.get(leg.symbol, (0.0, 0.0, 0.0, False))
                model = _model_px(leg, extreme, v, day)
                on_side = leg.option_type == (OptionType.PE if down else OptionType.CE)
                if not on_side:  # the other wing's prints came at a different time of day
                    px = model
                elif leg.side == OrderSide.SELL:
                    px = max(hi, model) if traded else model
                else:
                    px = min(lo, model) if traded and lo > 0 else model
                out[leg.symbol] = (max(0.05, px), traded)
            cost = sum(
                p if lg.side == OrderSide.SELL else -p
                for lg, (p, _t) in zip(legs, out.values(), strict=True)
            )
            cap = _width(legs)  # 0 for a naked strangle: nothing to cap at
            if cap > 0 and cost > cap:  # never worse than the defined max loss
                scale = cap / cost
                out = {s: (p * scale, t) for s, (p, t) in out.items()}
                cost = cap
            sev = cost
        else:
            # first trigger on the path open -> extreme
            start = spot_open
            exit_spot = extreme
            if spot_hit:
                exit_spot = strike_stop
            if prem_hit and loss(start, sv) < stop_mult * credit:
                lo_s, hi_s = start, extreme
                for _ in range(40):  # loss grows monotonically toward the extreme
                    mid = 0.5 * (lo_s + hi_s)
                    if loss(mid, sv) >= stop_mult * credit:
                        hi_s = mid
                    else:
                        lo_s = mid
                prem_spot = hi_s
                if not spot_hit or abs(prem_spot - start) < abs(exit_spot - start):
                    exit_spot = prem_spot
            elif prem_hit:
                exit_spot = start
            out = {}
            for leg, v in zip(legs, sv, strict=True):
                hi, lo, _c, traded = prints.get(leg.symbol, (0.0, 0.0, 0.0, False))
                out[leg.symbol] = (_model_px(leg, exit_spot, v, day), traded)
            sev = loss(exit_spot, sv)
        if best is None or sev > best[0]:
            best = (sev, out)
    return best[1] if best else None
