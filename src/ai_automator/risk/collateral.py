"""70% LIQUIDBEES / 30% NIFTYBEES collateral math and defined-risk lot sizing."""

from __future__ import annotations

import math

from pydantic import BaseModel

from ai_automator.config import CollateralConfig
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    OrderSide,
    TradeAction,
    TradeLeg,
    TradePlan,
)
from ai_automator.models import OptionType
from ai_automator.risk.payoff import analyze_legs_payoff


class CollateralSummary(BaseModel):
    total_effective_capital_inr: float
    effective_collateral_inr: float
    cash_equivalent_ratio: float
    max_allowed_margin_inr: float
    headroom_margin_inr: float
    current_utilization_pct: float
    meets_50_50_rule: bool


def compute_collateral_summary(
    snapshot: AccountMarginSnapshot,
    collateral_cfg: CollateralConfig,
    max_util_pct: float,
) -> CollateralSummary:
    """Compute effective capital, 50:50 cash-equivalent ratio, and margin headroom."""
    haircut_mult = 1.0 - collateral_cfg.haircut_pct
    if snapshot.effective_collateral_inr is not None:
        effective_collateral = float(snapshot.effective_collateral_inr)
    else:
        effective_collateral = (
            snapshot.liquidbees_value_inr + snapshot.niftybees_value_inr
        ) * haircut_mult

    if snapshot.liquidbees_value_inr > 0 or snapshot.niftybees_value_inr > 0:
        liquid_collateral = snapshot.liquidbees_value_inr * haircut_mult
    else:
        liquid_collateral = effective_collateral * collateral_cfg.liquidbees_pct

    total_capital = max(0.0, effective_collateral + snapshot.cash_balance_inr)
    cash_equiv = max(0.0, liquid_collateral + snapshot.cash_balance_inr)
    cash_equiv_ratio = (cash_equiv / total_capital) if total_capital > 0 else 0.0

    max_allowed = total_capital * (max_util_pct / 100.0)
    headroom = max(0.0, max_allowed - snapshot.utilized_margin_inr)
    util_pct = (
        (snapshot.utilized_margin_inr / total_capital) * 100.0 if total_capital > 0 else 100.0
    )

    return CollateralSummary(
        total_effective_capital_inr=round(total_capital, 2),
        effective_collateral_inr=round(effective_collateral, 2),
        cash_equivalent_ratio=round(cash_equiv_ratio, 4),
        max_allowed_margin_inr=round(max_allowed, 2),
        headroom_margin_inr=round(headroom, 2),
        current_utilization_pct=round(util_pct, 2),
        meets_50_50_rule=cash_equiv_ratio >= 0.50,
    )


def _validate_hedge_pair(
    buy_leg: TradeLeg,
    sell_leg: TradeLeg,
    is_credit: bool,
) -> None:
    if buy_leg.ratio != sell_leg.ratio:
        raise ValueError("Spread legs must have equal ratios")
    if buy_leg.option_type != sell_leg.option_type:
        raise ValueError("Spread legs must share option_type (CE/PE)")
    if buy_leg.expiry != sell_leg.expiry:
        raise ValueError("Spread legs must share the same expiry")
    if buy_leg.lot_size != sell_leg.lot_size:
        raise ValueError("Spread legs must share the same lot_size")
    if buy_leg.strike == sell_leg.strike:
        raise ValueError("Spread legs must have distinct strikes")

    if is_credit:
        if buy_leg.option_type == OptionType.CE and buy_leg.strike <= sell_leg.strike:
            raise ValueError("Bear Call credit spread requires BUY wing strike > SELL strike")
        if buy_leg.option_type == OptionType.PE and buy_leg.strike >= sell_leg.strike:
            raise ValueError("Bull Put credit spread requires BUY wing strike < SELL strike")
    else:
        if buy_leg.option_type == OptionType.CE and buy_leg.strike >= sell_leg.strike:
            raise ValueError("Bull Call debit spread requires BUY strike < SELL strike")
        if buy_leg.option_type == OptionType.PE and buy_leg.strike <= sell_leg.strike:
            raise ValueError("Bear Put debit spread requires BUY strike > SELL strike")


def compute_defined_risk_and_reward(plan: TradePlan) -> tuple[float, float]:
    """Deterministically compute (risk_per_lot_inr, reward_per_lot_inr) for defined-risk plans."""
    if any(leg.underlying != plan.underlying for leg in plan.legs):
        raise ValueError("All legs must share the plan underlying")
    if len({leg.exchange for leg in plan.legs}) > 1:
        raise ValueError("All legs must share the same exchange")
    if any(
        not all(math.isfinite(v) for v in (leg.reference_price, leg.bid, leg.ask))
        or ((leg.bid != 0 or leg.ask != 0) and not 0 < leg.bid <= leg.ask)
        for leg in plan.legs
    ):
        raise ValueError("Missing, crossed or non-finite executable quotes")
    # References may be midpoints. Risk must use the entry side of the market whenever
    # quotes are provided; quote-less analytical plans retain their explicit reference.
    plan = plan.model_copy(
        update={
            "legs": [
                leg.model_copy(
                    update={"reference_price": (leg.ask if leg.side == OrderSide.BUY else leg.bid)}
                )
                if leg.bid > 0 and leg.ask >= leg.bid
                else leg
                for leg in plan.legs
            ]
        }
    )
    buys = [leg for leg in plan.legs if leg.side == OrderSide.BUY]
    sells = [leg for leg in plan.legs if leg.side == OrderSide.SELL]

    if plan.naked_risk_per_unit is not None:
        # Undefined-risk short strangle: the risk is the loss at the strategy's premium stop
        # (gaps can lose more; the gate only allows this for risk.naked_strategies)
        if plan.action != TradeAction.STRANGLE or buys or len(sells) != 2:
            raise ValueError("A naked plan must be a STRANGLE of exactly 2 SELL legs")
        if {leg.option_type for leg in sells} != {OptionType.CE, OptionType.PE}:
            raise ValueError("A naked strangle needs one CE and one PE")
        if len({leg.expiry for leg in sells}) != 1 or len({leg.lot_size for leg in sells}) != 1:
            raise ValueError("Naked strangle legs must share expiry and lot size")
        credit = sum(leg.reference_price * leg.ratio for leg in sells)
        if credit <= 0:
            raise ValueError("A naked strangle must collect a positive credit")
        lot_size = sells[0].lot_size
        return (
            round(plan.naked_risk_per_unit * lot_size, 2),
            round(credit * lot_size, 2),
        )

    if plan.action == TradeAction.BUY_OPTION:
        if len(buys) != 1 or sells:
            raise ValueError("BUY_OPTION requires exactly 1 BUY leg and 0 SELL legs")
        leg = buys[0]
        # Never allow an optimistic LLM risk estimate to shrink below 50% of premium paid
        est_risk = plan.estimated_risk_per_unit
        if est_risk is None:
            unit_risk = leg.reference_price
        else:
            unit_risk = max(0.5 * leg.reference_price, min(leg.reference_price, est_risk))
        if unit_risk <= 0:
            raise ValueError("BUY_OPTION risk per unit must be positive")
        unit_reward = plan.estimated_reward_per_unit or 0.0
        return (
            round(unit_risk * leg.lot_size * leg.ratio, 2),
            round(unit_reward * leg.lot_size * leg.ratio, 2),
        )

    if plan.action == TradeAction.DEBIT_SPREAD:
        if len(buys) != 1 or len(sells) != 1:
            raise ValueError("DEBIT_SPREAD requires exactly 1 BUY and 1 SELL leg")
        buy_leg, sell_leg = buys[0], sells[0]
        _validate_hedge_pair(buy_leg, sell_leg, is_credit=False)
        net_debit = buy_leg.reference_price - sell_leg.reference_price
        if net_debit <= 0:
            raise ValueError("DEBIT_SPREAD must have positive net debit")
        width = abs(buy_leg.strike - sell_leg.strike)
        unit_risk = net_debit
        max_profit = max(0.0, width - net_debit)
        unit_reward = min(max_profit, plan.estimated_reward_per_unit or max_profit)
        return (
            round(unit_risk * buy_leg.lot_size * buy_leg.ratio, 2),
            round(unit_reward * buy_leg.lot_size * buy_leg.ratio, 2),
        )

    if plan.action == TradeAction.CREDIT_SPREAD:
        if len(buys) != 1 or len(sells) != 1:
            raise ValueError("CREDIT_SPREAD requires exactly 1 SELL and 1 protective BUY leg")
        buy_leg, sell_leg = buys[0], sells[0]
        _validate_hedge_pair(buy_leg, sell_leg, is_credit=True)
        net_credit = sell_leg.reference_price - buy_leg.reference_price
        if net_credit <= 0:
            raise ValueError("CREDIT_SPREAD must have positive net credit")
        width = abs(sell_leg.strike - buy_leg.strike)
        max_loss_unit = width - net_credit
        if max_loss_unit <= 0:
            raise ValueError("CREDIT_SPREAD max loss per unit must be positive")
        unit_risk = max_loss_unit
        unit_reward = min(net_credit, plan.estimated_reward_per_unit or net_credit)
        return (
            round(unit_risk * buy_leg.lot_size * buy_leg.ratio, 2),
            round(unit_reward * buy_leg.lot_size * buy_leg.ratio, 2),
        )

    if plan.action == TradeAction.IRON_FLY:
        if len(buys) != 2 or len(sells) != 2:
            raise ValueError("IRON_FLY requires 2 SELL legs and 2 protective BUY wings")
        if len({leg.expiry for leg in plan.legs}) != 1:
            raise ValueError("IRON_FLY legs must share the same expiry")
        if len({leg.lot_size for leg in plan.legs}) != 1:
            raise ValueError("IRON_FLY legs must share the same lot_size")
        if len({leg.ratio for leg in plan.legs}) != 1:
            raise ValueError("IRON_FLY legs must have equal ratios")
        ce_buys = [leg for leg in buys if leg.option_type == OptionType.CE]
        ce_sells = [leg for leg in sells if leg.option_type == OptionType.CE]
        pe_buys = [leg for leg in buys if leg.option_type == OptionType.PE]
        pe_sells = [leg for leg in sells if leg.option_type == OptionType.PE]
        if len(ce_buys) != 1 or len(ce_sells) != 1 or len(pe_buys) != 1 or len(pe_sells) != 1:
            raise ValueError("IRON_FLY must have 1 CE pair and 1 PE pair")
        _validate_hedge_pair(ce_buys[0], ce_sells[0], is_credit=True)
        _validate_hedge_pair(pe_buys[0], pe_sells[0], is_credit=True)
        if pe_sells[0].strike > ce_sells[0].strike:
            raise ValueError("Short put strike cannot exceed short call strike")
        net_credit = sum(leg.reference_price for leg in sells) - sum(
            leg.reference_price for leg in buys
        )
        if net_credit <= 0:
            raise ValueError("IRON_FLY must have positive net credit")
        ce_width = abs(ce_buys[0].strike - ce_sells[0].strike)
        pe_width = abs(pe_buys[0].strike - pe_sells[0].strike)
        wing_width = max(ce_width, pe_width)
        max_loss_unit = wing_width - net_credit
        if max_loss_unit <= 0:
            raise ValueError("IRON_FLY max loss per unit must be positive")
        unit_risk = max_loss_unit
        unit_reward = min(net_credit, plan.estimated_reward_per_unit or net_credit)
        lot_size = buys[0].lot_size
        ratio = buys[0].ratio
        return round(unit_risk * lot_size * ratio, 2), round(unit_reward * lot_size * ratio, 2)

    general_actions = {
        TradeAction.IRON_CONDOR,
        TradeAction.STRADDLE,
        TradeAction.STRANGLE,
        TradeAction.BUTTERFLY,
        TradeAction.BACKSPREAD,
        TradeAction.CALENDAR,
        TradeAction.CUSTOM_DEFINED_RISK,
    }
    if plan.action in general_actions:
        analysis = analyze_legs_payoff(
            plan.legs,
            estimated_risk_per_unit=plan.estimated_risk_per_unit,
            estimated_reward_per_unit=plan.estimated_reward_per_unit,
        )
        if not analysis.is_defined_risk:
            raise ValueError(analysis.reason)
        if analysis.max_loss_per_lot_inr <= 0:
            raise ValueError(f"{plan.action.value} max loss per lot must be positive")
        return analysis.max_loss_per_lot_inr, analysis.reward_per_lot_inr

    raise ValueError(f"Action {plan.action} does not open a defined-risk trade")


def calculate_defined_risk_lots(
    total_effective_capital_inr: float,
    headroom_margin_inr: float,
    max_risk_per_trade_pct: float,
    risk_per_lot_inr: float,
    margin_per_lot_inr: float,
    lots_cap: int,
    size_multiplier: float = 1.0,
) -> tuple[int, float, float]:
    """Compute approved lots bounded by risk budget, margin headroom, and plan cap."""
    if risk_per_lot_inr <= 0 or margin_per_lot_inr <= 0 or total_effective_capital_inr <= 0:
        return 0, 0.0, 0.0

    risk_budget_inr = (
        total_effective_capital_inr * (max_risk_per_trade_pct / 100.0) * size_multiplier
    )
    lots_by_risk = math.floor(risk_budget_inr / risk_per_lot_inr)
    lots_by_margin = math.floor(headroom_margin_inr / margin_per_lot_inr)
    approved_lots = max(0, min(lots_by_risk, lots_by_margin, lots_cap))
    if approved_lots <= 0:
        return 0, 0.0, 0.0

    max_loss_cap = round(min(risk_budget_inr, approved_lots * risk_per_lot_inr), 2)
    est_margin = round(approved_lots * margin_per_lot_inr, 2)
    return approved_lots, max_loss_cap, est_margin
