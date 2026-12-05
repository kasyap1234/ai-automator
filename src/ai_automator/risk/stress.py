"""Portfolio crash stress: what every open structure loses together if the market gaps one way.

The book is mostly short premium on correlated indices, so one sharp gap hits nearly every
position at once. Each structure here is defined-risk, so its worst case on a big down (or up)
move is its expiry payoff with spot far below (above) every strike: no prices, IVs or spots
needed, and the same numbers live and in the backtest. This is deliberately conservative: a 5-8%
gap before expiry loses less than this, a crash into expiry loses about this much.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ai_automator.execution_models import (
    ActivePosition,
    OptionType,
    OrderSide,
    PositionLeg,
    TradePlan,
)


@dataclass(frozen=True)
class StressLeg:
    side: OrderSide
    option_type: OptionType
    strike: float
    units: int  # lot_size x lots x ratio
    entry_price: float  # per unit, what was paid (BUY) / received (SELL)


def _payoff(legs: Iterable[StressLeg], spot: float) -> float:
    total = 0.0
    for leg in legs:
        if leg.option_type == OptionType.CE:
            intrinsic = max(0.0, spot - leg.strike)
        else:
            intrinsic = max(0.0, leg.strike - spot)
        sign = 1.0 if leg.side == OrderSide.BUY else -1.0
        total += sign * intrinsic * leg.units
    return total


def side_losses(legs: list[StressLeg], gap_pct: float = 10.0) -> tuple[float, float]:
    """(loss if spot collapses, loss if spot explodes) in INR, at expiry, >= 0.

    Spot is put ``gap_pct`` beyond the lowest (highest) strike. A defined-risk structure's
    payoff is flat beyond its strikes, so this equals its max loss on that side; uncovered
    short legs (a naked strangle) lose what a gap of that size past their strike costs."""
    if not legs:
        return 0.0, 0.0
    paid = sum(
        (leg.entry_price if leg.side == OrderSide.BUY else -leg.entry_price) * leg.units
        for leg in legs
    )
    top = max(leg.strike for leg in legs)
    bottom = min(leg.strike for leg in legs)
    down = paid - _payoff(legs, bottom * (1 - gap_pct / 100.0))
    up = paid - _payoff(legs, top * (1 + gap_pct / 100.0))
    return max(0.0, down), max(0.0, up)


def has_uncovered_short(legs: Iterable[PositionLeg | StressLeg]) -> bool:
    """True when calls or puts are net short (an undefined-risk, naked structure)."""
    net = {OptionType.CE: 0, OptionType.PE: 0}
    for leg in legs:
        units = getattr(leg, "units", None)
        if units is None:
            units = leg.lot_size * leg.lots * leg.ratio
        net[leg.option_type] += units if leg.side == OrderSide.BUY else -units
    return any(v < 0 for v in net.values())


def position_stress_legs(pos: ActivePosition) -> list[StressLeg]:
    return [
        StressLeg(
            side=leg.side,
            option_type=leg.option_type,
            strike=leg.strike,
            units=leg.lot_size * leg.lots * leg.ratio,
            entry_price=leg.avg_entry_price,
        )
        for leg in pos.legs
    ]


def plan_stress_legs(plan: TradePlan, lots: int) -> list[StressLeg]:
    """A plan's legs filled at the touch (buy at ask, sell at bid; mid when one-sided)."""
    out: list[StressLeg] = []
    for leg in plan.legs:
        px = leg.ask if leg.side == OrderSide.BUY else leg.bid
        if px <= 0:
            px = leg.reference_price
        out.append(
            StressLeg(
                side=leg.side,
                option_type=leg.option_type,
                strike=leg.strike,
                units=leg.lot_size * lots * leg.ratio,
                entry_price=px,
            )
        )
    return out


def book_side_losses(
    positions: Iterable[ActivePosition], skip_naked: bool = True
) -> tuple[float, float]:
    """Summed crash losses of every open position (positions without legs count as their
    max-loss cap on the side their direction loses on, both sides when neutral).

    Naked positions (risk.naked_strategies) are left out by default: they are exempt from the
    cap by design, and counting them would block every defined-risk entry while one is open."""
    down = up = 0.0
    for pos in positions:
        if pos.status != "OPEN":
            continue
        if skip_naked and pos.legs and has_uncovered_short(pos.legs):
            continue
        if pos.legs:
            d, u = side_losses(position_stress_legs(pos))
        else:
            cap = pos.max_loss_cap_inr
            d = cap if pos.direction.value in {"BULLISH", "NEUTRAL"} else 0.0
            u = cap if pos.direction.value in {"BEARISH", "NEUTRAL"} else 0.0
        down += d
        up += u
    return down, up


def max_lots_within_cap(
    plan: TradePlan, open_positions: Iterable[ActivePosition], cap_inr: float, lots: int
) -> tuple[int, tuple[float, float], tuple[float, float]]:
    """Largest lot count <= ``lots`` keeping both crash sides within ``cap_inr``.

    Returns (lots allowed, book (down, up) before the trade, plan (down, up) per lot)."""
    book = book_side_losses(open_positions)
    per_lot = side_losses(plan_stress_legs(plan, 1))
    allowed = lots
    for have, add in zip(book, per_lot, strict=True):
        if add <= 0:
            continue
        room = cap_inr - have
        allowed = min(allowed, int(room // add) if room > 0 else 0)
    return max(0, allowed), book, per_lot
