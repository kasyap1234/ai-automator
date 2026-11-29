"""Tests for the deterministic multi-regime playbook, coded checklist, positional support."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from ai_automator.backtest.engine import build_plan_from_intent
from ai_automator.config import CollateralConfig, ExecutionConfig, RiskConfig
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    ActivePosition,
    DailyRiskState,
    PositionDirection,
    TradeAction,
)
from ai_automator.interfaces.telegram import StrategyAdvisory
from ai_automator.risk.gate import RiskGate
from ai_automator.runtime.advisory_tracker import AdvisoryTracker
from ai_automator.strategies.features import MarketContext, build_context
from ai_automator.strategies.playbook import (
    DayMemory,
    EventWindow,
    PlaybookParams,
    checklist_violations,
    generate_intents,
)

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 11, 26, 9, 45, tzinfo=IST)


def _ctx(**kw) -> MarketContext:
    base = dict(
        symbol="NIFTY",
        now=NOW,
        spot=24_200.0,
        atr15=30.0,
        ema9_15=24_180.0,
        ema21_15=24_150.0,
        h1_trend=1,
        d_trend=1,
        day_open=24_120.0,
        orb_high=24_160.0,
        orb_low=24_100.0,
        sess_high=24_210.0,
        sess_low=24_100.0,
        twap=24_150.0,
        rsi5=60.0,
        last5_open=24_190.0,
        last5_close=24_200.0,
        prev_close=24_100.0,
        gap_pct=0.08,
        avg_range_pct_5d=1.0,
        avg_range_pct_20d=1.0,
        trendiness=0.7,
        minutes_since_open=30,
        atm_iv=15.0,
        call_wall=24_600.0,
        put_wall=23_800.0,
        dte=4,
        expiry=date(2026, 11, 30),
        strike_step=50.0,
    )
    base.update(kw)
    return MarketContext(**base)


ONLY = lambda *names: replace(PlaybookParams(), enabled=names)  # noqa: E731


def test_trend_orb_fires_bullish_with_atr_floor_and_2r_target() -> None:
    out = generate_intents(_ctx(), DayMemory(), ONLY("TREND_ORB"))
    assert len(out) == 1
    intent, violations = out[0]
    assert violations == []
    assert intent.direction == PositionDirection.BULLISH
    assert intent.stop_low <= 24_200.0 - 30.0  # >= 1x ATR15 away
    risk = 24_200.0 - intent.stop_low
    assert intent.target == pytest.approx(24_200.0 + 2.0 * risk)


def test_trend_orb_routed_off_in_low_iv_and_after_1030() -> None:
    assert generate_intents(_ctx(atm_iv=11.0), DayMemory(), ONLY("TREND_ORB")) == []
    assert generate_intents(_ctx(minutes_since_open=90), DayMemory(), ONLY("TREND_ORB")) == []


def test_checklist_blocks_fighting_both_trends_wall_and_repeat_failure() -> None:
    p = ONLY("TREND_ORB")
    intent, _ = generate_intents(_ctx(), DayMemory(), p)[0]
    # C2: long into both 1d and 1h downtrends
    assert any(
        v.startswith("C2")
        for v in checklist_violations(intent, _ctx(d_trend=-1, h1_trend=-1), DayMemory(), None, p)
    )
    # C3: call wall closer than 1R
    assert any(
        v.startswith("C3")
        for v in checklist_violations(intent, _ctx(call_wall=24_210.0), DayMemory(), None, p)
    )
    # C4: same setup already stopped out today
    mem = DayMemory(stopped={("NIFTY", "TREND_ORB", "BULLISH")})
    assert any(v.startswith("C4") for v in checklist_violations(intent, _ctx(), mem, None, p))
    # C1: HIGH macro event within the block window
    ev = [EventWindow(when=NOW + timedelta(minutes=30), scope="MACRO", severity="HIGH")]
    assert any(v.startswith("C1") for v in checklist_violations(intent, _ctx(), DayMemory(), ev, p))


def test_range_fade_needs_stretch_rsi_and_reversal_bar() -> None:
    ctx = _ctx(
        minutes_since_open=120,
        trendiness=0.3,
        spot=24_200.0,
        twap=24_150.0,
        rsi5=72.0,
        last5_open=24_210.0,
        last5_close=24_200.0,
        d_trend=0,
        h1_trend=0,
    )
    ((intent, violations),) = generate_intents(ctx, DayMemory(), ONLY("RANGE_FADE"))
    assert violations == []
    assert intent.direction == PositionDirection.BEARISH and intent.target == 24_150.0
    # no reversal bar -> no fade
    assert (
        generate_intents(replace(ctx, last5_close=24_215.0), DayMemory(), ONLY("RANGE_FADE")) == []
    )


@pytest.mark.parametrize(
    ("d_trend", "structure", "call", "put"),
    [
        (1, "credit_spread", False, True),
        (-1, "credit_spread", True, False),
        (0, "iron_condor", True, True),
    ],
)
def test_swing_credit_side_follows_daily_trend(d_trend, structure, call, put) -> None:
    ctx = _ctx(minutes_since_open=335, d_trend=d_trend, dte=3)
    ((intent, _),) = generate_intents(ctx, DayMemory(), ONLY("SWING_CREDIT"))
    assert intent.holding == "swing" and intent.structure == structure
    assert (intent.short_call is not None) is call and (intent.short_put is not None) is put
    em = 24_200.0 * 0.15 * np.sqrt(3 / 365)
    if put:
        assert intent.short_put <= 24_200.0 - 0.8 * em
    if call:
        assert intent.short_call >= 24_200.0 + 0.8 * em
    # one shot per symbol per day
    mem = DayMemory(fired={("NIFTY", "SWING_CREDIT"): 1})
    assert generate_intents(ctx, mem, ONLY("SWING_CREDIT")) == []


def test_swing_trend_daily_breakout() -> None:
    ctx = _ctx(minutes_since_open=335, d_high20=24_050.0, d_low20=23_500.0, d_atr=200.0, dte=6)
    ((intent, _),) = generate_intents(ctx, DayMemory(), ONLY("SWING_TREND"))
    assert intent.direction == PositionDirection.BULLISH and intent.stop_on_close_only
    assert intent.stop_low == pytest.approx(24_000.0)
    # a marginal break (< 0.5 d_ATR beyond the 20d high) is filtered as likely chop
    marginal = _ctx(minutes_since_open=335, d_high20=24_150.0, d_low20=23_500.0, d_atr=200.0)
    assert generate_intents(marginal, DayMemory(), ONLY("SWING_TREND")) == []
    # ...and so is a breakout without an aligned daily trend
    flat = _ctx(minutes_since_open=335, d_high20=24_050.0, d_atr=200.0, d_trend=0, dte=6)
    assert generate_intents(flat, DayMemory(), ONLY("SWING_TREND")) == []


def _chain(spot: float = 24_200.0, expiry: str = "2026-11-30") -> pd.DataFrame:
    rows = []
    for k in np.arange(23_600, 24_850, 50):
        for ot in ("CE", "PE"):
            intrinsic = max(0.0, spot - k) if ot == "CE" else max(0.0, k - spot)
            px = intrinsic + max(2.0, 120.0 * np.exp(-abs(k - spot) / 250.0))
            rows.append(
                dict(
                    contract_symbol=f"NIFTY_{int(k)}_{ot}",
                    expiry=expiry,
                    strike=float(k),
                    option_type=ot,
                    ltp=px,
                    bid=px - 0.5,
                    ask=px + 0.5,
                    oi=1000,
                    iv=15.0,
                    lot_size=65,
                    spot_price=spot,
                )
            )
    return pd.DataFrame(rows)


def test_build_plan_debit_spread_and_iron_condor() -> None:
    t = pd.Timestamp(NOW)
    ((debit, _),) = generate_intents(_ctx(), DayMemory(), ONLY("TREND_ORB"))
    plan = build_plan_from_intent(debit, _chain(), t)
    assert plan.action == TradeAction.DEBIT_SPREAD
    assert [leg.strike for leg in plan.legs] == [24_200.0, 24_600.0]  # ATM / +8 strikes

    ctx = _ctx(minutes_since_open=335, d_trend=0, dte=3)
    ((condor, _),) = generate_intents(ctx, DayMemory(), ONLY("SWING_CREDIT"))
    plan = build_plan_from_intent(condor, _chain(), t)
    assert plan.action == TradeAction.IRON_CONDOR and len(plan.legs) == 4
    sells = sorted(leg.strike for leg in plan.legs if leg.side.value == "SELL")
    buys = sorted(leg.strike for leg in plan.legs if leg.side.value == "BUY")
    assert buys[0] < sells[0] < 24_200.0 < sells[1] < buys[1]


def test_build_context_point_in_time() -> None:
    idx5 = pd.date_range("2026-11-26 09:15", periods=8, freq="5min", tz=IST)
    c5 = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": np.linspace(100, 104, 8)}, index=idx5
    )
    idx15 = pd.date_range("2026-11-20 09:15", periods=60, freq="15min", tz=IST)
    idx15 = idx15.append(pd.DatetimeIndex([pd.Timestamp("2026-11-26 09:15", tz=IST)]))
    c15 = pd.DataFrame({"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0}, index=idx15)
    ctx = build_context(
        "X",
        idx5[-1].to_pydatetime() + timedelta(minutes=5),
        c5,
        c15,
        pd.DataFrame(),
        pd.DataFrame(),
        None,
    )
    assert ctx is not None
    assert ctx.orb_high == 102.0 and ctx.orb_low == 98.0
    assert ctx.spot == pytest.approx(104.0)
    assert ctx.minutes_since_open == 40


def _gate() -> RiskGate:
    return RiskGate(RiskConfig(min_credit_risk_reward=0.05), CollateralConfig(), ExecutionConfig())


def test_gate_product_windows_and_locks() -> None:
    ((debit, _),) = generate_intents(_ctx(), DayMemory(), ONLY("TREND_ORB"))
    plan = build_plan_from_intent(debit, _chain(), pd.Timestamp(NOW))
    acct = AccountMarginSnapshot(
        timestamp=NOW,
        cash_balance_inr=500_000,
        liquidbees_value_inr=350_000,
        niftybees_value_inr=150_000,
    )
    state = DailyRiskState(trading_date=NOW.date())
    swing_open = ActivePosition(
        position_id="S",
        plan_id="S",
        underlying="NIFTY",
        is_index=True,
        action=TradeAction.IRON_CONDOR,
        direction=PositionDirection.NEUTRAL,
        lots=1,
        max_loss_cap_inr=1.0,
        margin_used_inr=0.0,
        opened_at=NOW,
        product="NRML",
    )
    gate = _gate()
    # an open positional NIFTY book does not lock out an intraday NIFTY trade
    assert gate.evaluate_entry(plan, acct, state, [swing_open], NOW).approved
    # a positional plan is rejected inside the intraday-only window, accepted near the close
    nrml = plan.model_copy(update={"product": "NRML"})
    assert not gate.evaluate_entry(nrml, acct, state, [], NOW).approved
    late = NOW.replace(hour=14, minute=50)
    assert gate.evaluate_entry(nrml, acct, state, [], late).approved
    # but not a second positional book on the same underlying
    assert not gate.evaluate_entry(nrml, acct, state, [swing_open], late).approved


def test_tracker_carries_positional_overnight_and_exits_on_expiry_day(tmp_path) -> None:
    tracker = AdvisoryTracker(tmp_path / "t.db")
    adv = StrategyAdvisory(
        timestamp=datetime(2026, 11, 26, 14, 50, tzinfo=IST),
        regime="SWING_CREDIT",
        underlying="NIFTY",
        should_trade=True,
        verdict_label="TAKE_TRADE",
        action="IRON_CONDOR",
        direction="NEUTRAL",
        approved_lots=2,
        invalidation_low=23_900.0,
        invalidation_high=24_500.0,
        product="NRML",
        strategy="SWING_CREDIT",
        expiry="2026-11-30",
    )
    tracker.record_advisory(adv, entry_spot=24_200.0)
    sq = datetime(2026, 11, 26, 15, 12, tzinfo=IST)
    assert tracker.evaluate_live_alerts({"NIFTY": 24_210.0}, sq) == []  # no EOD squareoff
    nxt = datetime(2026, 11, 27, 10, 0, tzinfo=IST)
    assert len(tracker.get_open_tracked(trading_date=nxt.date())) == 1  # still monitored
    exp_day = datetime(2026, 11, 30, 9, 20, tzinfo=IST)
    alerts = tracker.evaluate_live_alerts({"NIFTY": 24_220.0}, exp_day)
    assert [a.title.split(":")[0] for a in alerts] == ["POSITIONAL TIME EXIT"]


def test_positional_premium_and_directional_books_coexist() -> None:
    ((debit, _),) = generate_intents(_ctx(), DayMemory(), ONLY("TREND_ORB"))
    plan = build_plan_from_intent(debit, _chain(), pd.Timestamp(NOW))
    late = NOW.replace(hour=14, minute=50)
    acct = AccountMarginSnapshot(
        timestamp=late,
        cash_balance_inr=500_000,
        liquidbees_value_inr=350_000,
        niftybees_value_inr=150_000,
    )
    state = DailyRiskState(trading_date=late.date())
    premium_open = ActivePosition(
        position_id="P",
        plan_id="P",
        underlying="NIFTY",
        is_index=True,
        action=TradeAction.IRON_CONDOR,
        direction=PositionDirection.NEUTRAL,
        lots=1,
        max_loss_cap_inr=1.0,
        margin_used_inr=0.0,
        opened_at=late,
        product="NRML",
        book="premium",
    )
    gate = _gate()
    trend = plan.model_copy(update={"product": "NRML", "book": "directional"})
    assert gate.evaluate_entry(trend, acct, state, [premium_open], late).approved
    second_premium = plan.model_copy(update={"product": "NRML", "book": "premium"})
    assert not gate.evaluate_entry(second_premium, acct, state, [premium_open], late).approved
