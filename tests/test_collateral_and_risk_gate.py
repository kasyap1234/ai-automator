"""Tests for 70/30 collateral sizing and deterministic Risk Gate enforcement."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from ai_automator.config import CollateralConfig, ExecutionConfig, RiskConfig
from ai_automator.data.provider import IST
from ai_automator.execution.costs import estimate_plan_roundtrip_charges_inr
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    ActivePosition,
    DailyRiskState,
    OrderSide,
    PositionDirection,
    PositionLeg,
    TradeAction,
    TradeLeg,
    TradePlan,
)
from ai_automator.models import OptionType
from ai_automator.risk.collateral import compute_collateral_summary, compute_defined_risk_and_reward
from ai_automator.risk.gate import RiskGate


def _account(utilized: float = 0.0) -> AccountMarginSnapshot:
    # 70% LIQUIDBEES (7L) + 30% NIFTYBEES (3L) = 10L raw -> 9L effective collateral (10% haircut)
    return AccountMarginSnapshot(
        timestamp=datetime(2026, 11, 26, 10, 0, tzinfo=IST),
        cash_balance_inr=0.0,
        liquidbees_value_inr=700_000.0,
        niftybees_value_inr=300_000.0,
        utilized_margin_inr=utilized,
    )


def _credit_spread(
    underlying: str = "NIFTY",
    sector: str = "INDEX",
    is_idx: bool = True,
) -> TradePlan:
    exp = date(2026, 12, 3)
    return TradePlan(
        plan_id=f"PLN-{underlying}",
        underlying=underlying,
        sector=sector,
        is_index=is_idx,
        action=TradeAction.CREDIT_SPREAD,
        direction=PositionDirection.BULLISH,
        legs=[
            TradeLeg(
                symbol=f"{underlying}_24000_PE",
                underlying=underlying,
                expiry=exp,
                strike=24000.0,
                option_type=OptionType.PE,
                side=OrderSide.SELL,
                lot_size=25,
                reference_price=120.0,
                bid=119.5,
                ask=120.5,
            ),
            TradeLeg(
                symbol=f"{underlying}_23800_PE",
                underlying=underlying,
                expiry=exp,
                strike=23800.0,
                option_type=OptionType.PE,
                side=OrderSide.BUY,
                lot_size=25,
                reference_price=40.0,
                bid=39.5,
                ask=40.5,
            ),
        ],
        estimated_margin_per_lot_inr=40_000.0,
        thesis="Bullish support hold",
    )


def _debit_spread_good_rr() -> TradePlan:
    exp = date(2026, 12, 3)
    return TradePlan(
        plan_id="PLN-DEBIT",
        underlying="NIFTY",
        sector="INDEX",
        is_index=True,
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
                lot_size=25,
                reference_price=150.0,
                bid=150.0,
                ask=150.0,
            ),
            TradeLeg(
                symbol="NIFTY_24200_CE",
                underlying="NIFTY",
                expiry=exp,
                strike=24200.0,
                option_type=OptionType.CE,
                side=OrderSide.SELL,
                lot_size=25,
                reference_price=70.0,
                bid=70.0,
                ask=70.0,
            ),
        ],
        # Net debit = 80, width = 200 -> max profit = 120 -> RR = 1.5 (>= 1.2)
        estimated_margin_per_lot_inr=25_000.0,
        thesis="Breakout debit spread",
    )


def _iron_fly_good_rr() -> TradePlan:
    exp = date(2026, 12, 3)
    return TradePlan(
        plan_id="PLN-IFLY",
        underlying="NIFTY",
        sector="INDEX",
        is_index=True,
        action=TradeAction.IRON_FLY,
        direction=PositionDirection.NEUTRAL,
        legs=[
            TradeLeg(
                symbol="NIFTY_24000_CE",
                underlying="NIFTY",
                expiry=exp,
                strike=24000.0,
                option_type=OptionType.CE,
                side=OrderSide.SELL,
                lot_size=25,
                reference_price=140.0,
            ),
            TradeLeg(
                symbol="NIFTY_24000_PE",
                underlying="NIFTY",
                expiry=exp,
                strike=24000.0,
                option_type=OptionType.PE,
                side=OrderSide.SELL,
                lot_size=25,
                reference_price=135.0,
            ),
            TradeLeg(
                symbol="NIFTY_24200_CE",
                underlying="NIFTY",
                expiry=exp,
                strike=24200.0,
                option_type=OptionType.CE,
                side=OrderSide.BUY,
                lot_size=25,
                reference_price=60.0,
            ),
            TradeLeg(
                symbol="NIFTY_23800_PE",
                underlying="NIFTY",
                expiry=exp,
                strike=23800.0,
                option_type=OptionType.PE,
                side=OrderSide.BUY,
                lot_size=25,
                reference_price=55.0,
            ),
        ],
        # Net credit = 275 - 115 = 160; wing = 200 -> max loss = 40 -> RR = 4.0
        estimated_margin_per_lot_inr=60_000.0,
        thesis="Rangebound expiry fly",
    )


def test_collateral_70_30_satisfies_50_50_rule_and_headroom() -> None:
    summary = compute_collateral_summary(_account(utilized=120_000.0), CollateralConfig(), 80.0)
    assert summary.total_effective_capital_inr == pytest.approx(900_000.0)
    assert summary.cash_equivalent_ratio == pytest.approx(0.70)
    assert summary.meets_50_50_rule is True
    # 80% of 9,00,000 = 7,20,000; minus 1,20,000 = 6,00,000 headroom
    assert summary.max_allowed_margin_inr == pytest.approx(720_000.0)
    assert summary.headroom_margin_inr == pytest.approx(600_000.0)


def test_defined_risk_math_all_structures_and_naked_short_rejected() -> None:
    risk_d, reward_d = compute_defined_risk_and_reward(_debit_spread_good_rr())
    assert risk_d == pytest.approx(2_000.0)
    assert reward_d == pytest.approx(3_000.0)

    risk_f, reward_f = compute_defined_risk_and_reward(_iron_fly_good_rr())
    assert risk_f == pytest.approx(1_000.0)
    assert reward_f == pytest.approx(4_000.0)

    # Naked short (no BUY leg) must raise
    naked = _credit_spread()
    naked.legs = [naked.legs[0]]
    with pytest.raises(ValueError, match="protective BUY"):
        compute_defined_risk_and_reward(naked)


def test_risk_gate_approves_valid_plan_and_sizes_correctly() -> None:
    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    state = DailyRiskState(trading_date=now.date())

    verdict = gate.evaluate_entry(
        plan=_debit_spread_good_rr(),
        account=_account(),
        state=state,
        active_positions=[],
        now_ist=now,
    )
    assert verdict.approved is True
    # 2% of 9,00,000 = 18,000 budget / 2,000 risk_per_lot = 9 lots (margin = 2,25,000 <= 7,20,000)
    assert verdict.approved_lots == 9
    assert verdict.max_loss_cap_inr == pytest.approx(18_000.0)
    assert verdict.computed_rr == pytest.approx(1.5)


def test_risk_gate_blocks_low_rr_window_drawdown_duplicate_and_correlation() -> None:
    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    state = DailyRiskState(trading_date=now.date())

    # 1. Credit spread with healthy RR=0.67 (>= 0.35 credit floor) is approved,
    #    while an overly tight credit spread (min_credit_risk_reward=0.80) is rejected
    ok_credit = gate.evaluate_entry(_credit_spread(), _account(), state, [], now)
    assert ok_credit.approved is True
    strict_gate = RiskGate(
        RiskConfig(min_credit_risk_reward=0.80), CollateralConfig(), ExecutionConfig()
    )
    bad_rr = strict_gate.evaluate_entry(_credit_spread(), _account(), state, [], now)
    assert bad_rr.approved is False
    assert any("Risk:Reward" in r for r in bad_rr.reasons)

    # 2. Outside entry window (09:20 and 14:40)
    early = gate.evaluate_entry(
        _debit_spread_good_rr(),
        _account(),
        state,
        [],
        datetime(2026, 11, 26, 9, 20, tzinfo=IST),
    )
    late = gate.evaluate_entry(
        _debit_spread_good_rr(),
        _account(),
        state,
        [],
        datetime(2026, 11, 26, 14, 40, tzinfo=IST),
    )
    assert not early.approved and not late.approved

    # 3. Daily 5% drawdown kill-switch (5% of 9L = 45,000)
    dd_state = DailyRiskState(trading_date=now.date(), realized_pnl_inr=-46_000.0)
    dd_verdict = gate.evaluate_entry(_debit_spread_good_rr(), _account(), dd_state, [], now)
    assert dd_verdict.approved is False
    assert any("drawdown" in r.lower() for r in dd_verdict.reasons)

    # 4. Duplicate pending lock
    dup = gate.evaluate_entry(
        _debit_spread_good_rr(),
        _account(),
        state,
        [],
        now,
        pending_symbols={"NIFTY"},
    )
    assert dup.approved is False
    assert any("Duplicate" in r for r in dup.reasons)

    # 5. Correlation cap (2 open INDEX trades blocks 3rd index trade MIDCPNIFTY)
    open_idx = [
        ActivePosition(
            position_id="P1",
            plan_id="PL1",
            underlying="BANKNIFTY",
            sector="INDEX",
            is_index=True,
            action=TradeAction.DEBIT_SPREAD,
            direction=PositionDirection.BULLISH,
            lots=1,
            legs=[
                PositionLeg(
                    symbol="BN_52000_CE",
                    underlying="BANKNIFTY",
                    expiry=date(2026, 12, 3),
                    strike=52000,
                    option_type=OptionType.CE,
                    side=OrderSide.BUY,
                    lot_size=15,
                    lots=1,
                    avg_entry_price=200.0,
                )
            ],
            max_loss_cap_inr=3000.0,
            margin_used_inr=20_000.0,
            opened_at=now,
        ),
        ActivePosition(
            position_id="P2",
            plan_id="PL2",
            underlying="FINNIFTY",
            sector="INDEX",
            is_index=True,
            action=TradeAction.DEBIT_SPREAD,
            direction=PositionDirection.BULLISH,
            lots=1,
            legs=[],
            max_loss_cap_inr=3000.0,
            margin_used_inr=20_000.0,
            opened_at=now,
        ),
    ]
    corr_blocked = gate.evaluate_entry(_debit_spread_good_rr(), _account(), state, open_idx, now)
    assert corr_blocked.approved is False
    assert any("Correlation cap" in r for r in corr_blocked.reasons)


def test_risk_gate_cooldown_attempts_and_consecutive_loss_half_size() -> None:
    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    t1 = datetime(2026, 11, 26, 10, 0, tzinfo=IST)
    state = DailyRiskState(trading_date=t1.date())

    # First SL loss on RELIANCE -> triggers 30m cooldown on RELIANCE
    state = gate.record_trade_closed(state, "RELIANCE", -4_000.0, hit_stop_loss=True, closed_at=t1)
    assert state.consecutive_losses == 1

    # Second SL loss on TCS at 10:15 -> triggers 45m global pause (until 11:00)
    t2 = t1 + timedelta(minutes=15)
    state = gate.record_trade_closed(state, "TCS", -4_000.0, hit_stop_loss=True, closed_at=t2)
    assert state.consecutive_losses == 2
    assert state.global_pause_until == t2 + timedelta(minutes=45)

    # During pause (10:30) -> NIFTY blocked
    v_paused = gate.evaluate_entry(
        _debit_spread_good_rr(), _account(), state, [], t2 + timedelta(minutes=15)
    )
    assert v_paused.approved is False
    assert any("pause" in r.lower() for r in v_paused.reasons)

    # After pause (11:05) -> NIFTY allowed at 0.5x size (9 lots -> floor(9000 / 2000) = 4 lots)
    v_half = gate.evaluate_entry(
        _debit_spread_good_rr(), _account(), state, [], t2 + timedelta(minutes=50)
    )
    assert v_half.approved is True
    assert v_half.size_multiplier_applied == pytest.approx(0.5)
    assert v_half.approved_lots == 4

    # A winning trade resets consecutive losses
    state = gate.record_trade_closed(
        state, "NIFTY", +8_000.0, hit_stop_loss=False, closed_at=t2 + timedelta(minutes=60)
    )
    assert state.consecutive_losses == 0
    assert state.global_pause_until is None

    # Max 2 attempts/day check on NIFTY
    state = gate.record_trade_closed(
        state, "NIFTY", +2_000.0, hit_stop_loss=False, closed_at=t2 + timedelta(minutes=80)
    )
    v_max_att = gate.evaluate_entry(
        _debit_spread_good_rr(), _account(), state, [], t2 + timedelta(minutes=90)
    )
    assert v_max_att.approved is False
    assert any("max 2 attempts" in r for r in v_max_att.reasons)


def test_risk_gate_intraday_buy_option_rr_and_floor_and_debit_spread_rr() -> None:
    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    state = DailyRiskState(trading_date=now.date())
    exp = date(2026, 12, 3)

    # 1. BUY_OPTION with stop+target and realistic intraday risk/reward passes R:R,
    # while lot sizing still uses conservative worst-case risk (>= 50% of premium).
    # 2% of 9L = 18,000 budget; leg ref=200 * lot=25 = 5,000; 50% floor = 2,500/lot -> 7 lots.
    buy_opt = TradePlan(
        plan_id="PLN-BUYOPT-OK",
        underlying="NIFTY",
        sector="INDEX",
        is_index=True,
        action=TradeAction.BUY_OPTION,
        direction=PositionDirection.BULLISH,
        legs=[
            TradeLeg(
                symbol="NIFTY_24000_CE",
                underlying="NIFTY",
                expiry=exp,
                strike=24000.0,
                option_type=OptionType.CE,
                side=OrderSide.BUY,
                lot_size=25,
                reference_price=200.0,
                bid=199.5,
                ask=200.5,
            )
        ],
        invalidation_price_low=23920.0,
        target_underlying_price=24200.0,
        estimated_risk_per_unit=40.0,
        estimated_reward_per_unit=60.0,
        estimated_margin_per_lot_inr=5_000.0,
        thesis="Intraday breakout option buy",
    )
    v_buy = gate.evaluate_entry(buy_opt, _account(), state, [], now)
    assert v_buy.approved is True
    assert v_buy.computed_rr == pytest.approx(1.5)
    assert v_buy.approved_lots == 7

    # 2. BUY_OPTION with unrealistically tiny stop (below 8% of 200 = 16) is floored at 16,
    # preventing an LLM from gaming R:R (reward=18 / 16 = 1.125 < 1.20 -> blocked).
    tiny_stop_opt = buy_opt.model_copy(
        update={
            "plan_id": "PLN-BUYOPT-TINY",
            "estimated_risk_per_unit": 2.0,
            "estimated_reward_per_unit": 18.0,
        }
    )
    v_tiny = gate.evaluate_entry(tiny_stop_opt, _account(), state, [], now)
    assert v_tiny.approved is False
    assert v_tiny.computed_rr == pytest.approx(1.125)
    assert any("Risk:Reward" in r for r in v_tiny.reasons)

    # 3. DEBIT_SPREAD with structural expiry R:R = 1.5 passes even if LLM gives
    # conservative intraday take-profit reward=40 (structural_rr=0.5 < 1.2),
    # whereas a structurally poor debit spread (net debit 110 on 200 width -> 0.818) is blocked.
    good_spread_conservative_tp = _debit_spread_good_rr().model_copy(
        update={"estimated_reward_per_unit": 40.0}
    )
    v_spread_ok = gate.evaluate_entry(good_spread_conservative_tp, _account(), state, [], now)
    assert v_spread_ok.approved is True
    assert v_spread_ok.computed_rr == pytest.approx(1.5)

    poor_spread = _debit_spread_good_rr().model_copy(
        update={
            "plan_id": "PLN-DEBIT-POOR",
            "legs": [
                _debit_spread_good_rr().legs[0].model_copy(update={"reference_price": 150.0}),
                _debit_spread_good_rr()
                .legs[1]
                .model_copy(update={"reference_price": 40.0, "bid": 40.0, "ask": 40.0}),
            ],
            "estimated_reward_per_unit": 90.0,
        }
    )
    v_spread_bad = gate.evaluate_entry(poor_spread, _account(), state, [], now)
    assert v_spread_bad.approved is False
    assert v_spread_bad.computed_rr == pytest.approx(0.818)
    assert any("Risk:Reward" in r for r in v_spread_bad.reasons)


def test_estimate_plan_roundtrip_charges_and_cost_to_reward_gate() -> None:
    spread_1lot = _debit_spread_good_rr()
    chg_1 = estimate_plan_roundtrip_charges_inr(spread_1lot, lots=1)
    chg_3 = estimate_plan_roundtrip_charges_inr(spread_1lot, lots=3)
    # 4 orders x Rs 20 + 18% GST = Rs 94.40 fixed brokerage floor + statutory fees
    assert chg_1 > 94.40
    assert chg_3 > chg_1

    exp = date(2026, 12, 3)
    buy_opt = TradePlan(
        plan_id="PLN-BUYOPT-CHG",
        underlying="NIFTY",
        sector="INDEX",
        is_index=True,
        action=TradeAction.BUY_OPTION,
        direction=PositionDirection.BULLISH,
        legs=[
            TradeLeg(
                symbol="NIFTY_24000_CE",
                underlying="NIFTY",
                expiry=exp,
                strike=24000.0,
                option_type=OptionType.CE,
                side=OrderSide.BUY,
                lot_size=25,
                reference_price=40.0,
                bid=39.5,
                ask=40.5,
            )
        ],
        invalidation_price_low=23950.0,
        target_underlying_price=24150.0,
        estimated_risk_per_unit=10.0,
        estimated_reward_per_unit=15.0,  # 15 * 25 = Rs 375 reward -> Rs 48+ charges > 12%
        estimated_margin_per_lot_inr=2_000.0,
        lots_cap=1,
        thesis="Low reward vs fixed brokerage",
    )
    chg_buy = estimate_plan_roundtrip_charges_inr(buy_opt, lots=1)
    assert chg_buy >= 47.20

    gate = RiskGate(
        RiskConfig(max_charges_to_reward_pct=12.0), CollateralConfig(), ExecutionConfig()
    )
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    verdict = gate.evaluate_entry(
        buy_opt, _account(), DailyRiskState(trading_date=now.date()), [], now
    )
    assert verdict.approved is False
    assert any("round-trip charges" in r.lower() for r in verdict.reasons)


def test_risk_gate_enforces_daily_trade_cap() -> None:
    gate = RiskGate(RiskConfig(max_trades_per_day=2), CollateralConfig(), ExecutionConfig())
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    state = DailyRiskState(
        trading_date=now.date(),
        symbol_attempts={"RELIANCE": 1, "HDFCBANK": 1},
    )
    verdict = gate.evaluate_entry(_debit_spread_good_rr(), _account(), state, [], now)
    assert verdict.approved is False
    assert any("Daily trade cap (2) reached" in r for r in verdict.reasons)


def test_credit_risk_uses_executable_prices_and_exact_hedge_quantities() -> None:
    plan = _credit_spread()
    short, long = plan.legs
    plan = plan.model_copy(
        update={
            "legs": [
                short.model_copy(update={"lot_size": 65, "bid": 100, "ask": 140}),
                long.model_copy(update={"lot_size": 65, "bid": 20, "ask": 60}),
            ],
            "position_size_scale": 0.98,
        }
    )
    # Midpoint credit is 80, but a touch entry collects only 40; loss is 160*65.
    assert compute_defined_risk_and_reward(plan) == (10_400, 2600)
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    gate = RiskGate(
        RiskConfig(
            max_risk_per_trade_pct=7, max_daily_drawdown_pct=10.5, min_credit_risk_reward=0.1
        ),
        CollateralConfig(),
        ExecutionConfig(),
    )
    verdict = gate.evaluate_entry(
        plan,
        AccountMarginSnapshot(timestamp=now, cash_balance_inr=400_000),
        DailyRiskState(trading_date=now.date()),
        [],
        now,
    )
    assert verdict.approved and verdict.approved_lots == 2
    assert verdict.max_loss_cap_inr == 20_800  # <= 27,440 weighted budget; 3 lots is not
    doubled = plan.model_copy(
        update={"legs": [leg.model_copy(update={"ratio": 2}) for leg in plan.legs]}
    )
    assert compute_defined_risk_and_reward(doubled) == (20_800, 5200)
    unhedged = plan.model_copy(
        update={"legs": [plan.legs[0].model_copy(update={"ratio": 2}), plan.legs[1]]}
    )
    with pytest.raises(ValueError, match="equal ratios"):
        compute_defined_risk_and_reward(unhedged)
    mixed = plan.model_copy(
        update={"legs": [plan.legs[0], plan.legs[1].model_copy(update={"underlying": "BANKNIFTY"})]}
    )
    with pytest.raises(ValueError, match="underlying"):
        compute_defined_risk_and_reward(mixed)


def test_negative_cash_reduces_collateral_capital_and_headroom() -> None:
    account = _account().model_copy(update={"cash_balance_inr": -100_000})
    summary = compute_collateral_summary(account, CollateralConfig(), max_util_pct=80)
    assert summary.total_effective_capital_inr == 800_000
    assert summary.headroom_margin_inr == 640_000


def test_risk_gate_rejects_quote_less_entry_and_invalid_iron_fly_hedges() -> None:
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    plan = _debit_spread_good_rr()
    plan = plan.model_copy(
        update={"legs": [leg.model_copy(update={"bid": 0, "ask": 0}) for leg in plan.legs]}
    )
    verdict = gate.evaluate_entry(
        plan, _account(), DailyRiskState(trading_date=now.date()), [], now
    )
    assert not verdict.approved and any("bid/ask" in r for r in verdict.reasons)
    fly = _iron_fly_good_rr()
    for update in ({"ratio": 2}, {"expiry": date(2026, 12, 10)}, {"lot_size": 65}):
        invalid = fly.model_copy(
            update={"legs": [fly.legs[0].model_copy(update=update), *fly.legs[1:]]}
        )
        with pytest.raises(ValueError):
            compute_defined_risk_and_reward(invalid)


def test_risk_gate_rr_reason_shows_three_decimals_near_the_floor() -> None:
    # 2026-12-03 live: credit R:R 0.099 against a 0.10 floor was logged as
    # "Risk:Reward 0.10 below minimum 0.10".
    gate = RiskGate(RiskConfig(min_credit_risk_reward=0.10), CollateralConfig(), ExecutionConfig())
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    state = DailyRiskState(trading_date=now.date())
    base = _credit_spread()
    sell, buy = base.legs
    plan = base.model_copy(
        update={
            "legs": [
                sell.model_copy(update={"reference_price": 32.8, "bid": 32.75, "ask": 32.85}),
                buy.model_copy(update={"reference_price": 14.72, "bid": 14.7, "ask": 14.75}),
            ]
        }
    )
    verdict = gate.evaluate_entry(plan, _account(), state, [], now)
    assert verdict.approved is False
    assert "Risk:Reward 0.099 below minimum 0.100" in verdict.reasons
