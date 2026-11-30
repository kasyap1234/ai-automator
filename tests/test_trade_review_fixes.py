"""Regression tests from the 2026-11-30 live trade review (MIDCPNIFTY TREND_ORB stop-out)."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from test_rules_playbook import IST, NOW, ONLY, _chain, _ctx

from ai_automator.backtest.engine import build_plan_from_intent
from ai_automator.interfaces.telegram import StrategyAdvisory, format_strategy_advisory
from ai_automator.models import UnderlyingUniverseItem
from ai_automator.runtime.advisory_tracker import AdvisoryTracker
from ai_automator.runtime.live_runner import LiveSessionRecorderLoop
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
from ai_automator.strategies.playbook import DayMemory, PlaybookParams, generate_intents

# today's alert: MIDCPNIFTY bull call spread, 1 lot of 120
MIDCP_LEGS = [
    {
        "symbol": "MIDCPNIFTY 14525 CE 29 DEC 26",
        "side": "BUY",
        "option_type": "CE",
        "strike": 14525.0,
        "bid": 343.6,
        "ask": 344.1,
        "ratio": 1,
        "lot_size": 120,
        "delta": 0.55,
    },
    {
        "symbol": "MIDCPNIFTY 14725 CE 29 DEC 26",
        "side": "SELL",
        "option_type": "CE",
        "strike": 14725.0,
        "bid": 245.4,
        "ask": 247.05,
        "ratio": 1,
        "lot_size": 120,
        "delta": 0.42,
    },
]


def _midcp_advisory(**kw) -> StrategyAdvisory:
    base = dict(
        timestamp=datetime(2026, 11, 30, 9, 45, 24, tzinfo=IST),
        regime="TREND_ORB",
        underlying="MIDCPNIFTY",
        should_trade=True,
        verdict_label="TAKE_TRADE",
        action="DEBIT_SPREAD",
        direction="BULLISH",
        approved_lots=1,
        total_quantity=120,
        position_size_scale=0.36,
        max_loss_cap_inr=11714.4,
        estimated_margin_inr=45000.0,
        computed_rr=2.0,
        invalidation_low=14471.625,
        target_price=14601.15,
        initial_thesis="ORB up-break, EMA9/21 + TWAP aligned, h1=1",
        product="MIS",
        strategy="TREND_ORB",
        expiry="2026-12-29",
        legs=MIDCP_LEGS,
    )
    base.update(kw)
    return StrategyAdvisory(**base)


def test_intraday_strategies_off_by_default_and_only_on_tested_indices() -> None:
    assert not {"TREND_ORB", "TREND_PULLBACK", "RANGE_FADE", "RS_MOMENTUM"} & set(
        PlaybookParams().enabled
    )
    assert generate_intents(_ctx(symbol="MIDCPNIFTY"), DayMemory(), ONLY("TREND_ORB")) == []
    ((intent, _),) = generate_intents(_ctx(), DayMemory(), ONLY("TREND_ORB"))
    assert intent.strategy == "TREND_ORB"
    everywhere = replace(ONLY("TREND_ORB"), intraday_symbols=None)
    assert len(generate_intents(_ctx(symbol="MIDCPNIFTY"), DayMemory(), everywhere)) == 1


def test_orb_stop_at_far_side_of_range() -> None:
    # ORB 24100-24160, spot 24200, ATR15 30: the stop sits at the range low, not its midpoint
    ((far, _),) = generate_intents(_ctx(), DayMemory(), ONLY("TREND_ORB"))
    assert far.stop_low == pytest.approx(24_100.0)
    mid_params = replace(ONLY("TREND_ORB"), orb_stop_frac=0.5)
    ((mid, _),) = generate_intents(_ctx(), DayMemory(), mid_params)
    assert mid.stop_low == pytest.approx(24_130.0)


def test_entry_alert_shows_orders_real_max_loss_and_money_at_stop() -> None:
    adv = _midcp_advisory()
    stop, target = TradingEngineOrchestrator._delta_pnl_at_levels(adv, 14514.8, 1)
    # 0.13 net delta x -43 spot x 120, minus crossing the spread in and out: ~ -INR 930,
    # versus the "-1.01R" / INR 11.7k risk the old alert implied
    assert stop == pytest.approx(-932, abs=2)
    assert target is not None and target > 1000
    msg = format_strategy_advisory(
        adv.model_copy(update={"est_pnl_at_stop_inr": stop, "est_pnl_at_target_inr": target})
    )
    assert "BUY MIDCPNIFTY 14525 CE 29 DEC 26 @ <= 344.10" in msg
    assert "SELL MIDCPNIFTY 14725 CE 29 DEC 26 @ >= 245.40" in msg
    assert "Net debit `98.70/unit` = `INR 11,844`" in msg
    assert "*Max loss:* `INR 11,844`" in msg
    assert "Place the BUY leg(s) first" in msg
    assert "at stop ~INR -932" in msg
    assert "Exit triggers (spot, 5-min close)" in msg
    assert "Risk Cap" not in msg
    assert msg.count("`") % 2 == 0


def test_wide_quotes_warning() -> None:
    legs = [dict(MIDCP_LEGS[0]), dict(MIDCP_LEGS[1], bid=230.0, ask=250.0)]
    msg = format_strategy_advisory(_midcp_advisory(legs=legs))
    assert "Wide quotes" in msg


def test_exit_alert_carries_money_pnl(tmp_path) -> None:
    tracker = AdvisoryTracker(tmp_path / "t.db")
    adv_id = tracker.record_advisory(_midcp_advisory(), entry_spot=14514.8)
    t = datetime(2026, 11, 30, 10, 5, 2, tzinfo=IST)
    quotes = {
        MIDCP_LEGS[0]["symbol"]: SimpleNamespace(bid=309.5, ask=310.6, ltp=310.1),
        MIDCP_LEGS[1]["symbol"]: SimpleNamespace(bid=216.8, ask=218.0, ltp=217.35),
    }
    (alert,) = tracker.evaluate_live_alerts({"MIDCPNIFTY": 14471.3}, t, leg_quotes=quotes)
    assert alert.title == "EXIT ALERT: MIDCPNIFTY SL HIT"
    # sell 309.5 - buy back 218.0 = 91.5 vs 98.7 paid -> -7.2 x 120
    assert "Est. P&L `INR -864` for 1 lot(s)" in alert.body
    assert "Spot R: `-1.01`" in alert.body
    with sqlite3.connect(tmp_path / "t.db") as conn:
        (pnl,) = conn.execute(
            "SELECT est_pnl_inr FROM tracked_advisories WHERE advisory_id = ?", (adv_id,)
        ).fetchone()
    assert pnl == -864


def test_exit_alert_without_quotes_still_fires(tmp_path) -> None:
    tracker = AdvisoryTracker(tmp_path / "t.db")
    tracker.record_advisory(_midcp_advisory(), entry_spot=14514.8)
    t = datetime(2026, 11, 30, 10, 5, 2, tzinfo=IST)
    (alert,) = tracker.evaluate_live_alerts({"MIDCPNIFTY": 14471.3}, t)
    assert alert.title == "EXIT ALERT: MIDCPNIFTY SL HIT" and "Est. P&L" not in alert.body


@pytest.mark.asyncio
async def test_recorder_only_records_requested_symbols(tmp_path) -> None:
    fetched: list[str] = []

    async def get_fno_universe():
        return [
            UnderlyingUniverseItem(symbol=s, is_index=True)
            for s in ("NIFTY", "MIDCPNIFTY", "RELIANCE")
        ]

    async def get_candles(symbol, tf, limit=200, as_of=None):
        fetched.append(symbol)
        idx = pd.DatetimeIndex([pd.Timestamp("2026-11-30 09:15", tz=IST)])
        return pd.DataFrame(
            {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [0]},
            index=idx,
        )

    async def get_available_expiries(symbol, as_of=None):
        return [date(2026, 12, 29)]

    async def get_option_chain(symbol, expiry, as_of=None):
        return None

    async def get_market_breadth(as_of=None):
        raise AssertionError("breadth disabled")

    provider = SimpleNamespace(
        get_fno_universe=get_fno_universe,
        get_candles=get_candles,
        get_available_expiries=get_available_expiries,
        get_option_chain=get_option_chain,
        get_market_breadth=get_market_breadth,
    )
    loop = LiveSessionRecorderLoop(
        provider,  # type: ignore[arg-type]
        recordings_root=tmp_path,
        symbols=["NIFTY", "MIDCPNIFTY"],
        include_breadth=False,
    )
    stats = await loop.record_once(datetime(2026, 11, 30, 10, 0, tzinfo=IST))
    assert stats["universe"] == 2 and stats["errors"] == 0
    assert set(fetched) == {"NIFTY", "MIDCPNIFTY"}
    assert (tmp_path / "2026-11-30" / "candles.parquet").exists()


# ---------------------------------------------------------------- crash cap (risk/stress.py)
def _stress_leg(side, ot, strike, px, units=65):
    from ai_automator.execution_models import OptionType, OrderSide
    from ai_automator.risk.stress import StressLeg

    return StressLeg(OrderSide(side), OptionType(ot), strike, units, px)


def test_side_losses_of_defined_risk_structures() -> None:
    from ai_automator.risk.stress import side_losses

    # short put spread 23500/23300 for 40 credit: loses (200 - 40) x 65 on a crash only
    put_spread = [_stress_leg("BUY", "PE", 23_300, 10), _stress_leg("SELL", "PE", 23_500, 50)]
    assert side_losses(put_spread) == pytest.approx((160 * 65, 0.0))
    # bull call debit spread: the whole debit on a crash, nothing on a rally
    debit = [_stress_leg("BUY", "CE", 24_200, 120), _stress_leg("SELL", "CE", 24_400, 40)]
    assert side_losses(debit) == pytest.approx((80 * 65, 0.0))
    # iron condor (wings 200, credit 60): either side can lose width - credit
    condor = put_spread + [
        _stress_leg("SELL", "CE", 24_500, 30),
        _stress_leg("BUY", "CE", 24_700, 10),
    ]
    assert side_losses(condor) == pytest.approx((140 * 65, 140 * 65))


def _gate_setup(cap_pct: float):
    from ai_automator.config import CollateralConfig, ExecutionConfig, RiskConfig
    from ai_automator.execution_models import AccountMarginSnapshot, DailyRiskState
    from ai_automator.risk.gate import RiskGate

    acct = AccountMarginSnapshot(
        timestamp=NOW, cash_balance_inr=400_000.0, liquidbees_value_inr=0, niftybees_value_inr=0
    )
    cfg = RiskConfig(
        max_risk_per_trade_pct=7.0,
        max_daily_drawdown_pct=10.5,
        min_risk_reward=0.5,
        max_charges_to_reward_pct=50.0,
        max_correlated_positions=10,
        max_concurrent_trades=10,
        max_crash_loss_pct=cap_pct,
    )
    gate = RiskGate(cfg, CollateralConfig(), ExecutionConfig())
    return gate, acct, DailyRiskState(trading_date=NOW.date())


def _open_put_spread(units_lots: int, pid: str = "P1"):
    from ai_automator.execution_models import (
        ActivePosition,
        OptionType,
        OrderSide,
        PositionDirection,
        PositionLeg,
        TradeAction,
    )

    def leg(side, k, px):
        return PositionLeg(
            symbol=f"NIFTY_{k}_PE",
            underlying="BANKNIFTY",
            expiry=date(2026, 12, 8),
            strike=k,
            option_type=OptionType.PE,
            side=OrderSide(side),
            lot_size=65,
            lots=units_lots,
            avg_entry_price=px,
        )

    return ActivePosition(
        position_id=pid,
        plan_id=pid,
        underlying="BANKNIFTY",
        is_index=True,
        action=TradeAction.CREDIT_SPREAD,
        direction=PositionDirection.BULLISH,
        lots=units_lots,
        legs=[leg("BUY", 23_300.0, 10.0), leg("SELL", 23_500.0, 50.0)],
        max_loss_cap_inr=160 * 65 * units_lots,
        margin_used_inr=0.0,
        opened_at=NOW,
        product="NRML",
        book="premium",
    )


def test_crash_cap_cuts_lots_then_blocks() -> None:
    from ai_automator.risk.stress import plan_stress_legs, side_losses

    ((intent, _),) = generate_intents(_ctx(), DayMemory(), ONLY("TREND_ORB"))
    plan = build_plan_from_intent(intent, _chain(), pd.Timestamp(NOW))
    plan = plan.model_copy(update={"position_size_scale": 1.0})  # 7% budget: several lots
    per_lot_down, _ = side_losses(plan_stress_legs(plan, 1))
    assert per_lot_down > 0

    gate, acct, state = _gate_setup(0.0)
    free = gate.evaluate_entry(plan, acct, state, [], NOW)
    assert free.approved and free.approved_lots >= 3

    # open book already loses 10 lots x 160 x 65 = INR 104k on a crash; cap 30% = INR 120k
    book = [_open_put_spread(10)]
    gate, acct, state = _gate_setup(30.0)
    v = gate.evaluate_entry(plan, acct, state, book, NOW)
    room = 120_000 - 104_000
    assert v.approved and v.approved_lots == int(room // per_lot_down) < free.approved_lots
    assert any(w.startswith("CRASH_CAP") for w in v.warnings)

    gate, acct, state = _gate_setup(26.0)  # INR 104k limit: nothing left
    v = gate.evaluate_entry(plan, acct, state, book, NOW)
    assert not v.approved and any(r.startswith("Crash cap") for r in v.reasons)


def test_tracked_advisories_carry_legs_for_the_crash_cap() -> None:
    from ai_automator.risk.stress import position_stress_legs, side_losses
    from ai_automator.runtime.advisory_tracker import TrackedAdvisory

    adv = TrackedAdvisory(
        advisory_id=1,
        trading_date=date(2026, 11, 30),
        created_at=datetime(2026, 11, 30, 9, 45, tzinfo=IST),
        underlying="MIDCPNIFTY",
        regime="TREND_ORB",
        action="DEBIT_SPREAD",
        direction="BULLISH",
        verdict_label="TAKE_TRADE",
        entry_spot=14514.8,
        approved_lots=1,
        expiry=date(2026, 12, 29),
        legs=MIDCP_LEGS,
    )
    legs = TradingEngineOrchestrator._tracked_legs(adv)
    assert [(leg.side.value, leg.avg_entry_price) for leg in legs] == [
        ("BUY", 344.1),
        ("SELL", 245.4),
    ]
    from ai_automator.execution_models import (
        ActivePosition,
        PositionDirection,
        TradeAction,
    )

    pos = ActivePosition(
        position_id="A",
        plan_id="A",
        underlying="MIDCPNIFTY",
        action=TradeAction.DEBIT_SPREAD,
        direction=PositionDirection.BULLISH,
        lots=1,
        legs=legs,
        max_loss_cap_inr=11_844.0,
        margin_used_inr=0.0,
        opened_at=NOW,
    )
    assert side_losses(position_stress_legs(pos)) == pytest.approx((98.7 * 120, 0.0))
