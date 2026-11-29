"""Deterministic pre-entry stop/target hygiene applied to every AI trade plan.

Runs BEFORE entry, so pushing a stop out to the ATR floor is part of sizing the trade (the
RiskGate then sizes lots off the wider risk); it never touches a live position's stop.
"""

from __future__ import annotations

from ai_automator.execution_models import PositionDirection, TradePlan


def enforce_plan_levels(
    plan: TradePlan,
    spot: float,
    atr_15m: float | None,
    min_stop_atr_mult: float = 1.0,
    min_target_r: float = 2.0,
) -> tuple[TradePlan, list[str]]:
    """Floor the underlying stop at ``min_stop_atr_mult * ATR15m`` and the target at
    ``min_target_r`` x stop distance. Neutral plans and missing inputs pass through unchanged."""
    if spot <= 0 or plan.direction == PositionDirection.NEUTRAL:
        return plan, []

    notes: list[str] = []
    min_dist = min_stop_atr_mult * atr_15m if atr_15m and atr_15m > 0 else 0.0
    low, high, target = (
        plan.invalidation_price_low,
        plan.invalidation_price_high,
        plan.target_underlying_price,
    )

    if plan.direction == PositionDirection.BULLISH:
        if min_dist > 0 and (low is None or low >= spot or spot - low < min_dist):
            new_low = round(spot - min_dist, 2)
            notes.append(f"Stop moved to ATR floor {new_low:.2f} (was {low})")
            low = new_low
        if low is not None and low < spot and min_target_r > 0:
            min_tgt = round(spot + min_target_r * (spot - low), 2)
            if target is None or target < min_tgt:
                notes.append(f"Target raised to {min_target_r:.1f}R {min_tgt:.2f} (was {target})")
                target = min_tgt
    else:
        if min_dist > 0 and (high is None or high <= spot or high - spot < min_dist):
            new_high = round(spot + min_dist, 2)
            notes.append(f"Stop moved to ATR floor {new_high:.2f} (was {high})")
            high = new_high
        if high is not None and high > spot and min_target_r > 0:
            min_tgt = round(spot - min_target_r * (high - spot), 2)
            if target is None or target > min_tgt:
                notes.append(f"Target lowered to {min_target_r:.1f}R {min_tgt:.2f} (was {target})")
                target = min_tgt

    if not notes:
        return plan, []
    updated = plan.model_copy(
        update={
            "invalidation_price_low": low,
            "invalidation_price_high": high,
            "target_underlying_price": target,
        }
    )
    return updated, notes
