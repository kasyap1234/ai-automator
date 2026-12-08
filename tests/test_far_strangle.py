"""FAR_STRANGLE: the naked far-OTM weekly strangle and the risk gate's naked exception."""

from __future__ import annotations

import math
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from ai_automator.backtest import engine as eng
from ai_automator.backtest.daily_market import contract_symbol
from ai_automator.config import CollateralConfig, ExecutionConfig, RiskConfig
from ai_automator.data.provider import IST
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    ActivePosition,
    DailyRiskState,
    OrderSide,
    PositionDirection,
    PositionLeg,
    TradeAction,
    TradePlan,
)
from ai_automator.interfaces.telegram import StrategyAdvisory, format_strategy_advisory
from ai_automator.models import OptionType
from ai_automator.risk.collateral import compute_defined_risk_and_reward
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.stress import StressLeg, book_side_losses, side_losses
from ai_automator.strategies.playbook import PlaybookParams, _far_strangle, book_of
from tests.test_rules_playbook import _ctx

EXP = date(2026, 12, 1)  # Tuesday
ENTRY = datetime(2026, 11, 27, 15, 16, tzinfo=IST)  # Friday: Mon + Tue left


def test_fires_two_sessions_before_expiry_with_shorts_1_6_expected_moves_out():
    ctx = _ctx(now=ENTRY, expiry=EXP, dte=4, minutes_since_open=361, atm_iv=15.0)
    it = _far_strangle(ctx, PlaybookParams())
    assert it is not None and it.structure == "short_strangle" and it.book == "naked"
    em = 24_200 * 0.15 * math.sqrt(4 / 365)
    assert it.short_call == math.ceil((24_200 + 1.6 * em) / 50) * 50
    assert it.short_put == math.floor((24_200 - 1.6 * em) / 50) * 50
    assert it.premium_target_pct is None and it.premium_stop_mult == 2.0
    assert it.stop_low is None and it.stop_high is None  # premium stop only
    assert it.lots_cap == 1
    # three sessions left (Thursday entry), another symbol, or before 15:00: no trade
    thu = ENTRY.replace(day=26)
    assert (
        _far_strangle(_ctx(now=thu, expiry=EXP, dte=5, minutes_since_open=361), PlaybookParams())
        is None
    )
    assert (
        _far_strangle(
            _ctx(symbol="BANKNIFTY", now=ENTRY, expiry=EXP, dte=4, minutes_since_open=361),
            PlaybookParams(),
        )
        is None
    )
    assert (
        _far_strangle(_ctx(now=ENTRY, expiry=EXP, dte=4, minutes_since_open=200), PlaybookParams())
        is None
    )
    assert book_of("FAR_STRANGLE") == "naked"


def _chain() -> pd.DataFrame:
    rows = []
    for k in range(23_000, 25_550, 50):
        for ot in ("CE", "PE"):
            otm = (k - 24_200) if ot == "CE" else (24_200 - k)
            px = max(0.5, 150 * math.exp(-max(otm, 0) / 250)) + max(-otm, 0)
            rows.append(
                dict(
                    contract_symbol=contract_symbol("NIFTY", EXP, float(k), ot),
                    expiry=EXP.isoformat(),
                    strike=float(k),
                    option_type=ot,
                    ltp=round(px, 2),
                    bid=round(px - 0.05, 2),
                    ask=round(px + 0.05, 2),
                    oi=1e6,
                    lot_size=65,
                    spot_price=24_200.0,
                    delta=float("nan"),
                )
            )
    return pd.DataFrame(rows)


def _plan() -> TradePlan:
    it = _far_strangle(_ctx(now=ENTRY, expiry=EXP, dte=4, minutes_since_open=361), PlaybookParams())
    plan = eng.build_plan_from_intent(it, _chain(), pd.Timestamp(ENTRY))
    assert plan is not None
    return plan


def test_plan_is_two_sold_legs_sized_on_the_stop():
    plan = _plan()
    assert plan.action == TradeAction.STRANGLE and plan.strategy == "FAR_STRANGLE"
    assert {leg.side for leg in plan.legs} == {OrderSide.SELL}
    credit = sum(leg.bid for leg in plan.legs)
    assert plan.naked_risk_per_unit == pytest.approx(2.0 * credit)
    assert plan.estimated_margin_per_lot_inr == pytest.approx(0.12 * 24_200 * 65)
    assert plan.lots_cap == 1
    risk, reward = compute_defined_risk_and_reward(plan)
    assert risk == pytest.approx(2.0 * credit * 65) and reward == pytest.approx(credit * 65)


def test_a_naked_plan_with_a_long_leg_is_rejected():
    plan = _plan()
    bad = plan.model_copy(
        update={"legs": [plan.legs[0], plan.legs[1].model_copy(update={"side": OrderSide.BUY})]}
    )
    with pytest.raises(ValueError):
        compute_defined_risk_and_reward(bad)


def _account() -> AccountMarginSnapshot:
    return AccountMarginSnapshot(timestamp=ENTRY, cash_balance_inr=400_000.0)


def _gate(naked: list[str]) -> RiskGate:
    return RiskGate(
        RiskConfig(naked_strategies=naked, max_crash_loss_pct=20.0, min_credit_risk_reward=0.10),
        CollateralConfig(),
        ExecutionConfig(),
    )


def test_gate_allows_naked_only_for_listed_strategies():
    plan = _plan().model_copy(update={"product": "NRML"})
    state = DailyRiskState(trading_date=ENTRY.date())
    no = _gate([]).evaluate_entry(plan, _account(), state, [], ENTRY)
    assert not no.approved and any("Naked" in r for r in no.reasons)
    yes = _gate(["FAR_STRANGLE"]).evaluate_entry(plan, _account(), state, [], ENTRY)
    assert yes.approved, yes.reasons
    assert yes.approved_lots == 1  # lots_cap, although the stop risk would allow more
    assert any(w.startswith("NAKED") for w in yes.warnings)  # crash cap exempt, gap loss shown


def test_crash_stress_is_unchanged_for_spreads_and_finite_for_naked_legs():
    spread = [
        StressLeg(OrderSide.SELL, OptionType.PE, 24_000, 65, 20.0),
        StressLeg(OrderSide.BUY, OptionType.PE, 23_800, 65, 8.0),
    ]
    assert side_losses(spread) == (pytest.approx((200 - 12) * 65), 0.0)
    naked = [
        StressLeg(OrderSide.SELL, OptionType.PE, 23_500, 65, 10.0),
        StressLeg(OrderSide.SELL, OptionType.CE, 24_900, 65, 10.0),
    ]
    down, up = side_losses(naked, gap_pct=10.0)
    assert down == pytest.approx(2_350 * 65 - 20 * 65)
    assert up == pytest.approx(2_490 * 65 - 20 * 65)

    def pos(legs):
        return ActivePosition(
            position_id="p",
            plan_id="p",
            underlying="NIFTY",
            direction=PositionDirection.NEUTRAL,
            action=TradeAction.STRANGLE,
            opened_at=ENTRY,
            margin_used_inr=1.0,
            lots=1,
            legs=[
                PositionLeg(
                    symbol=f"s{i}",
                    underlying="NIFTY",
                    expiry=EXP,
                    strike=lg.strike,
                    option_type=lg.option_type,
                    side=lg.side,
                    lot_size=65,
                    lots=1,
                    avg_entry_price=lg.entry_price,
                )
                for i, lg in enumerate(legs)
            ],
            max_loss_cap_inr=1.0,
            status="OPEN",
        )

    # an open naked strangle does not count against other entries' crash cap
    assert book_side_losses([pos(naked)]) == (0.0, 0.0)
    assert book_side_losses([pos(spread)])[0] == pytest.approx((200 - 12) * 65)


def test_premium_stop_works_without_a_take_profit(monkeypatch):
    monkeypatch.setattr(eng, "_mark_cost_to_close", lambda mkt, o, snap: -31.0)
    it = SimpleNamespace(
        stop_on_close_only=False,
        direction=PositionDirection.NEUTRAL,
        structure="short_strangle",
        trail_atr=None,
        premium_target_pct=None,
        premium_stop_mult=2.0,
        holding="swing",
        underlying="NIFTY",
        exit_days_before_expiry=0,
        max_hold_days=10,
    )
    o = SimpleNamespace(
        intent=it,
        stop_low=None,
        stop_high=None,
        target=None,
        net_entry=-10.0,
        expiry=EXP,
        entry_day=ENTRY.date(),
    )
    mkt = SimpleNamespace(snapshot_at_or_before=lambda sym, now: now)
    now = pd.Timestamp("2026-11-30 15:15", tz="Asia/Kolkata")
    sw = (eng.time(15, 10), eng.time(15, 15), None)
    assert eng._exit_reason(mkt, o, 24_200.0, now, *sw) == "STOP"  # cost 31 >= 3x credit 10
    monkeypatch.setattr(eng, "_mark_cost_to_close", lambda mkt, o, snap: -29.0)
    assert eng._exit_reason(mkt, o, 24_200.0, now, *sw) == ""


def test_alert_says_the_loss_is_not_capped():
    adv = StrategyAdvisory(
        timestamp=ENTRY,
        verdict_label="TAKE_TRADE",
        underlying="NIFTY",
        should_trade=True,
        regime="FAR_STRANGLE",
        action="STRANGLE",
        direction="NEUTRAL",
        approved_lots=1,
        max_loss_cap_inr=2_600.0,
        estimated_margin_inr=190_000.0,
        computed_rr=0.5,
        strategy="FAR_STRANGLE",
        risk_flags=[
            "NAKED: loss is not capped. A 10% gap past a short strike loses about "
            "INR 150,000; the stop at INR 2,600 assumes it fills"
        ],
    )
    text = format_strategy_advisory(adv)
    assert "NOT CAPPED" in text and "worst case at expiry" not in text


def test_entry_counts_sessions_on_the_callers_calendar():
    """A backtest counts sessions on the dataset's own days, so a movable holiday the live
    holiday list doesn't know (older years) still shifts the entry a session earlier."""
    p = PlaybookParams()
    # Thursday, three weekdays before expiry, but one is a holiday: two sessions left
    thu = ENTRY.replace(day=26)
    ctx = _ctx(now=thu, expiry=EXP, dte=5, minutes_since_open=361, sessions_to_expiry=2)
    assert _far_strangle(ctx, p) is not None
    ctx = _ctx(now=ENTRY, expiry=EXP, dte=4, minutes_since_open=361, sessions_to_expiry=1)
    assert _far_strangle(ctx, p) is None


def test_daily_market_counts_sessions_on_its_own_days():
    from ai_automator.market_calendar import TradingCalendar
    from ai_automator.strategies.features import _sessions_to_expiry

    days = {date(2024, 7, d) for d in (11, 12, 15, 16, 18)}  # 17th: Muharram, not in data
    cal = TradingCalendar(observed=days)
    # Monday 15th: Tue 16 + Thu 18 = two sessions to the Thursday expiry
    assert _sessions_to_expiry(date(2024, 7, 15), date(2024, 7, 18), cal) == 2
    assert _sessions_to_expiry(date(2024, 7, 15), None, cal) is None


def test_config_rejects_unknown_strategy_names():
    from ai_automator.config import RuntimeConfig

    with pytest.raises(ValueError, match="FAR_STRANGEL"):
        RuntimeConfig(rules_strategies=["SWING_CREDIT", "FAR_STRANGEL"])
    with pytest.raises(ValueError, match="FAR_STRANGEL"):
        RiskConfig(naked_strategies=["FAR_STRANGEL"])
    assert RiskConfig(naked_strategies=["FAR_STRANGLE"]).naked_strategies == ["FAR_STRANGLE"]
