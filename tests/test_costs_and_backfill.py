"""Tests for NSE options cost model, spread risk floor, and BS Greeks backfill."""

from __future__ import annotations

from datetime import date

import pytest

from ai_automator.data.upstox_backfill import compute_bs_iv_and_greeks, synthesize_bid_ask
from ai_automator.execution.costs import NSEOptionsCostModel, compute_leg_charges_inr
from ai_automator.execution_models import (
    OrderSide,
    PositionDirection,
    TradeAction,
    TradeLeg,
    TradePlan,
)
from ai_automator.models import OptionType
from ai_automator.risk.collateral import compute_defined_risk_and_reward


def test_nse_options_cost_model_buy_vs_sell() -> None:
    model = NSEOptionsCostModel()
    buy_chg = compute_leg_charges_inr(OrderSide.BUY, price=150.0, qty=65, model=model)
    sell_chg = compute_leg_charges_inr(OrderSide.SELL, price=150.0, qty=65, model=model)

    # BUY: 20 brokerage + 0.30 stamp + 3.42 txn + 0.01 SEBI + 4.22 GST ~= 27.95
    assert 27.0 <= buy_chg <= 29.0
    # SELL adds 0.10% STT = 9.75 -> ~37.40
    assert sell_chg > buy_chg + 9.0


def test_spread_risk_floor_ignores_understated_llm_estimate() -> None:
    exp = date(2026, 12, 3)
    plan = TradePlan(
        plan_id="PLN-F",
        underlying="NIFTY",
        action=TradeAction.DEBIT_SPREAD,
        direction=PositionDirection.BULLISH,
        legs=[
            TradeLeg(
                symbol="NIFTY_24000_CE",
                underlying="NIFTY",
                expiry=exp,
                strike=24000.0,
                option_type=OptionType.CE,
                side=OrderSide.BUY,
                lot_size=65,
                reference_price=160.0,
            ),
            TradeLeg(
                symbol="NIFTY_24200_CE",
                underlying="NIFTY",
                expiry=exp,
                strike=24200.0,
                option_type=OptionType.CE,
                side=OrderSide.SELL,
                lot_size=65,
                reference_price=60.0,
            ),
        ],
        estimated_risk_per_unit=5.0,
        estimated_margin_per_lot_inr=45_000.0,
    )
    risk_lot, _ = compute_defined_risk_and_reward(plan)
    assert risk_lot == pytest.approx(100.0 * 65)


def test_bs_iv_and_greeks_inversion_and_bid_ask() -> None:
    iv, delta, gamma, theta, vega = compute_bs_iv_and_greeks(
        option_price=220.0,
        spot=24500.0,
        strike=24500.0,
        tte_years=7.0 / 365.0,
        option_type=OptionType.CE,
    )
    assert 10.0 <= iv <= 30.0
    assert 0.45 <= delta <= 0.60
    assert gamma > 0
    assert theta < 0
    assert vega > 0

    bid, ask = synthesize_bid_ask(150.0, spot=24500.0, strike=24500.0, is_index=True)
    assert 0 < bid < 150.0 < ask
