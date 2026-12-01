"""Tests for General Payoff-Curve Verifier, ratio spreads, and dynamic position morphing."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from ai_automator.config import CollateralConfig, ExecutionConfig, RiskConfig
from ai_automator.data.provider import IST
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    DailyRiskState,
    OrderSide,
    PositionDirection,
    TradeAction,
    TradeLeg,
    TradePlan,
)
from ai_automator.models import OptionType
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.payoff import analyze_legs_payoff


def _leg(
    strike: float,
    opt: OptionType,
    side: OrderSide,
    px: float,
    ratio: int = 1,
    expiry: date = date(2026, 12, 3),
) -> TradeLeg:
    return TradeLeg(
        symbol=f"NIFTY_{int(strike)}_{opt.value}",
        underlying="NIFTY",
        expiry=expiry,
        strike=strike,
        option_type=opt,
        side=side,
        lot_size=25,
        ratio=ratio,
        reference_price=px,
        bid=px - 0.5,
        ask=px + 0.5,
    )


def test_payoff_verifier_supports_all_defined_risk_structures_and_rejects_naked() -> None:
    # 1. Long Call Butterfly (1 : -2 : 1) -> max loss = 20*25 = 500, max profit = 80*25 = 2000
    bfly = [
        _leg(24000, OptionType.CE, OrderSide.BUY, 180.0, ratio=1),
        _leg(24100, OptionType.CE, OrderSide.SELL, 110.0, ratio=2),
        _leg(24200, OptionType.CE, OrderSide.BUY, 60.0, ratio=1),
    ]
    a_bfly = analyze_legs_payoff(bfly)
    assert a_bfly.is_defined_risk is True
    assert a_bfly.max_loss_per_lot_inr == pytest.approx(500.0)
    assert a_bfly.max_profit_per_lot_inr == pytest.approx(2000.0)

    # 2. Long Strangle (2 BUY legs) -> max loss = 110*25 = 2750, uncapped upside (None)
    strangle = [
        _leg(24100, OptionType.CE, OrderSide.BUY, 60.0),
        _leg(23900, OptionType.PE, OrderSide.BUY, 50.0),
    ]
    a_str = analyze_legs_payoff(strangle, estimated_reward_per_unit=180.0)
    assert a_str.is_defined_risk is True
    assert a_str.max_loss_per_lot_inr == pytest.approx(2750.0)
    assert a_str.max_profit_per_lot_inr is None
    assert a_str.reward_per_lot_inr == pytest.approx(4500.0)

    # 3. Call Ratio Backspread (-1 : +2) -> net_call = +1 >= 0, bounded loss = 130*25
    backspread = [
        _leg(24000, OptionType.CE, OrderSide.SELL, 150.0, ratio=1),
        _leg(24100, OptionType.CE, OrderSide.BUY, 90.0, ratio=2),
    ]
    a_back = analyze_legs_payoff(backspread, estimated_reward_per_unit=250.0)
    assert a_back.is_defined_risk is True
    assert a_back.max_loss_per_lot_inr == pytest.approx(3250.0)

    # 4. Iron Condor (4 legs)
    condor = [
        _leg(24200, OptionType.CE, OrderSide.SELL, 70.0),
        _leg(24400, OptionType.CE, OrderSide.BUY, 25.0),
        _leg(23800, OptionType.PE, OrderSide.SELL, 65.0),
        _leg(23600, OptionType.PE, OrderSide.BUY, 20.0),
    ]
    a_condor = analyze_legs_payoff(condor)
    assert a_condor.is_defined_risk is True
    # Net credit = 90; width = 200 -> max loss = 110*25 = 2750
    assert a_condor.max_loss_per_lot_inr == pytest.approx(2750.0)
    assert a_condor.max_profit_per_lot_inr == pytest.approx(2250.0)

    # 5. Cross-expiry Calendar Spread (Sell Dec 3 24000 CE, Buy Dec 10 24000 CE)
    calendar = [
        _leg(24000, OptionType.CE, OrderSide.SELL, 110.0, expiry=date(2026, 12, 3)),
        _leg(24000, OptionType.CE, OrderSide.BUY, 165.0, expiry=date(2026, 12, 10)),
    ]
    a_cal = analyze_legs_payoff(calendar, estimated_reward_per_unit=90.0)
    assert a_cal.is_defined_risk is True
    assert a_cal.max_loss_per_lot_inr == pytest.approx(55.0 * 25)

    # 6. Reject Short Strangle & Unhedged Front Ratio (+1 : -2) & Inverted Calendar
    short_strangle = [
        _leg(24100, OptionType.CE, OrderSide.SELL, 60.0),
        _leg(23900, OptionType.PE, OrderSide.SELL, 50.0),
    ]
    assert analyze_legs_payoff(short_strangle).is_defined_risk is False

    front_ratio = [
        _leg(24000, OptionType.CE, OrderSide.BUY, 150.0, ratio=1),
        _leg(24100, OptionType.CE, OrderSide.SELL, 90.0, ratio=2),
    ]
    assert analyze_legs_payoff(front_ratio).is_defined_risk is False

    bad_calendar = [
        _leg(24000, OptionType.CE, OrderSide.BUY, 110.0, expiry=date(2026, 12, 3)),
        _leg(24000, OptionType.CE, OrderSide.SELL, 165.0, expiry=date(2026, 12, 10)),
    ]
    assert analyze_legs_payoff(bad_calendar).is_defined_risk is False


@pytest.mark.asyncio
async def test_risk_gate_and_ratio_butterfly_execution() -> None:
    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    plan = TradePlan(
        plan_id="PLN-BFLY",
        underlying="NIFTY",
        sector="INDEX",
        is_index=True,
        action=TradeAction.BUTTERFLY,
        direction=PositionDirection.NEUTRAL,
        legs=[
            _leg(24000, OptionType.CE, OrderSide.BUY, 180.0, ratio=1),
            _leg(24100, OptionType.CE, OrderSide.SELL, 110.0, ratio=2),
            _leg(24200, OptionType.CE, OrderSide.BUY, 60.0, ratio=1),
        ],
        estimated_margin_per_lot_inr=30_000.0,
        thesis="Pinned target 24100",
    )
    account = AccountMarginSnapshot(
        timestamp=now, liquidbees_value_inr=700_000.0, niftybees_value_inr=300_000.0
    )
    verdict = gate.evaluate_entry(plan, account, DailyRiskState(trading_date=now.date()), [], now)
    assert verdict.approved is True
    # Executable debit: 180.5 - 2*109.5 + 60.5 = 22, not the 20-point midpoint.
    assert verdict.computed_rr == pytest.approx(3.545)
