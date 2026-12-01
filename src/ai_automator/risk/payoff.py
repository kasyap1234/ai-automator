"""General numerical Payoff-Curve Verifier for arbitrary defined-risk option structures."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from ai_automator.execution_models import OrderSide, PositionLeg, TradeLeg
from ai_automator.models import OptionType


class PayoffAnalysis(BaseModel):
    is_defined_risk: bool
    reason: str = "OK"
    net_call_qty: int = 0
    net_put_qty: int = 0
    net_premium_per_unit: float = 0.0  # >0 = net credit, <0 = net debit
    max_loss_per_lot_inr: float = 0.0
    max_profit_per_lot_inr: float | None = None
    reward_per_lot_inr: float = 0.0
    breakevens: list[float] = Field(default_factory=list)


def _leg_price(leg: TradeLeg | PositionLeg) -> float:
    ref = getattr(leg, "reference_price", None)
    if ref is not None:
        return float(ref)
    return float(getattr(leg, "avg_entry_price", 0.0))


def _leg_signed_qty(leg: TradeLeg | PositionLeg) -> int:
    ratio = int(getattr(leg, "ratio", 1))
    return ratio if leg.side == OrderSide.BUY else -ratio


def _expiry_payoff_at_spot(
    spot: float,
    legs: Sequence[TradeLeg | PositionLeg],
    net_premium: float,
) -> float:
    total = net_premium
    for leg in legs:
        q = _leg_signed_qty(leg)
        if leg.option_type == OptionType.CE:
            total += q * max(0.0, spot - leg.strike)
        else:
            total += q * max(0.0, leg.strike - spot)
    return total


def analyze_legs_payoff(
    legs: Sequence[TradeLeg | PositionLeg],
    estimated_risk_per_unit: float | None = None,
    estimated_reward_per_unit: float | None = None,
) -> PayoffAnalysis:
    """Verify zero uncapped naked exposure and compute exact worst-case loss/reward."""
    if not legs:
        return PayoffAnalysis(is_defined_risk=False, reason="No option legs provided")

    if len({leg.underlying for leg in legs}) != 1:
        return PayoffAnalysis(
            is_defined_risk=False, reason="All legs must share the same underlying"
        )
    if len({leg.exchange for leg in legs}) != 1:
        return PayoffAnalysis(is_defined_risk=False, reason="All legs must share the same exchange")

    lot_sizes = {leg.lot_size for leg in legs}
    if len(lot_sizes) != 1:
        return PayoffAnalysis(
            is_defined_risk=False,
            reason="All legs in a structure must share the same lot_size",
        )
    lot_size = next(iter(lot_sizes))

    net_call = sum(_leg_signed_qty(leg) for leg in legs if leg.option_type == OptionType.CE)
    net_put = sum(_leg_signed_qty(leg) for leg in legs if leg.option_type == OptionType.PE)

    if net_call < 0 or net_put < 0:
        return PayoffAnalysis(
            is_defined_risk=False,
            reason=(
                "Uncapped naked short exposure: short leg lacks protective BUY hedge "
                f"(net_call={net_call}, net_put={net_put})"
            ),
            net_call_qty=net_call,
            net_put_qty=net_put,
        )

    # Net premium (>0 credit, <0 debit)
    net_premium = 0.0
    for leg in legs:
        px = _leg_price(leg)
        ratio = int(getattr(leg, "ratio", 1))
        net_premium += (-px * ratio) if leg.side == OrderSide.BUY else (px * ratio)

    expiries = sorted({leg.expiry for leg in legs})
    if len(expiries) > 1:
        # Cross-expiry (Calendar / Diagonal): every expiry's short qty must be covered by
        # long qty at the same or later expiry (otherwise short survives uncapped)
        for opt_t in (OptionType.CE, OptionType.PE):
            typed_legs = [leg for leg in legs if leg.option_type == opt_t]
            for exp in expiries:
                later_or_eq_net = sum(
                    _leg_signed_qty(leg) for leg in typed_legs if leg.expiry >= exp
                )
                if later_or_eq_net < 0:
                    return PayoffAnalysis(
                        is_defined_risk=False,
                        reason=(
                            f"Cross-expiry short {opt_t.value} at {exp} is not covered by a "
                            "long leg at the same or later expiry"
                        ),
                        net_call_qty=net_call,
                        net_put_qty=net_put,
                    )

        # Conservative max loss for calendar/diagonal: debit paid + any adverse strike gap
        ce_strikes_buy = [
            leg.strike
            for leg in legs
            if leg.option_type == OptionType.CE and leg.side == OrderSide.BUY
        ]
        ce_strikes_sell = [
            leg.strike
            for leg in legs
            if leg.option_type == OptionType.CE and leg.side == OrderSide.SELL
        ]
        pe_strikes_buy = [
            leg.strike
            for leg in legs
            if leg.option_type == OptionType.PE and leg.side == OrderSide.BUY
        ]
        pe_strikes_sell = [
            leg.strike
            for leg in legs
            if leg.option_type == OptionType.PE and leg.side == OrderSide.SELL
        ]
        adverse_gap = 0.0
        if ce_strikes_buy and ce_strikes_sell:
            adverse_gap += max(0.0, max(ce_strikes_buy) - min(ce_strikes_sell))
        if pe_strikes_buy and pe_strikes_sell:
            adverse_gap += max(0.0, max(pe_strikes_sell) - min(pe_strikes_buy))

        max_loss_unit = max(0.0, -net_premium) + adverse_gap
        if max_loss_unit <= 0:
            return PayoffAnalysis(
                is_defined_risk=False,
                reason="Calendar/diagonal worst-case loss must be strictly positive",
                net_call_qty=net_call,
                net_put_qty=net_put,
            )
        unit_risk = (
            max(max_loss_unit, estimated_risk_per_unit)
            if estimated_risk_per_unit is not None
            else max_loss_unit
        )
        unit_reward = (
            estimated_reward_per_unit
            if estimated_reward_per_unit is not None
            else max(0.0, net_premium)
        )
        return PayoffAnalysis(
            is_defined_risk=True,
            net_call_qty=net_call,
            net_put_qty=net_put,
            net_premium_per_unit=round(net_premium, 4),
            max_loss_per_lot_inr=round(unit_risk * lot_size, 2),
            max_profit_per_lot_inr=None,
            reward_per_lot_inr=round(unit_reward * lot_size, 2),
            breakevens=[],
        )

    # Single-expiry exact piecewise-linear payoff evaluation across all kinks
    strikes = sorted({leg.strike for leg in legs})
    kinks = [0.0, *strikes, strikes[-1] * 1.5]
    payoffs = [_expiry_payoff_at_spot(s, legs, net_premium) for s in kinks]

    min_payoff = min(payoffs)
    max_loss_unit = max(0.0, -min_payoff)

    # Uncapped upside if net_call > 0 (e.g. Straddle, Strangle, Call Backspread)
    max_profit_unit: float | None = None if net_call > 0 else max(0.0, max(payoffs))

    breakevens: list[float] = []
    for i in range(len(kinks) - 1):
        y1, y2 = payoffs[i], payoffs[i + 1]
        if (y1 < 0 < y2) or (y1 > 0 > y2):
            s1, s2 = kinks[i], kinks[i + 1]
            be = s1 + (0.0 - y1) * (s2 - s1) / (y2 - y1)
            breakevens.append(round(be, 2))

    unit_risk = (
        max(max_loss_unit, estimated_risk_per_unit)
        if (estimated_risk_per_unit is not None and max_loss_unit > 0)
        else max_loss_unit
    )
    if max_profit_unit is not None:
        unit_reward = (
            min(max_profit_unit, estimated_reward_per_unit)
            if estimated_reward_per_unit is not None
            else max_profit_unit
        )
    else:
        unit_reward = estimated_reward_per_unit or 0.0

    return PayoffAnalysis(
        is_defined_risk=True,
        net_call_qty=net_call,
        net_put_qty=net_put,
        net_premium_per_unit=round(net_premium, 4),
        max_loss_per_lot_inr=round(unit_risk * lot_size, 2),
        max_profit_per_lot_inr=(
            round(max_profit_unit * lot_size, 2) if max_profit_unit is not None else None
        ),
        reward_per_lot_inr=round(unit_reward * lot_size, 2),
        breakevens=breakevens,
    )
