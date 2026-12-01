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
    # C3 is keyed on an explicit set, not the "TREND" name prefix
    renamed = replace(intent, strategy="TREND_SOMETHING_NEW")
    assert not any(
        v.startswith("C3")
        for v in checklist_violations(renamed, _ctx(call_wall=24_210.0), DayMemory(), None, p)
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
    p = replace(ONLY("SWING_CREDIT"), sc_bear_side=True)
    ((intent, _),) = generate_intents(ctx, DayMemory(), p)
    assert intent.holding == "swing" and intent.structure == structure
    assert (intent.short_call is not None) is call and (intent.short_put is not None) is put
    em = 24_200.0 * 0.15 * np.sqrt(3 / 365)
    if put:
        assert intent.short_put <= 24_200.0 - 0.8 * em
    if call:
        assert intent.short_call >= 24_200.0 + 0.8 * em
    # one shot per symbol per day
    mem = DayMemory(fired={("NIFTY", "SWING_CREDIT"): 1})
    assert generate_intents(ctx, mem, p) == []
    # default since 2026-11-30: no bear call spreads in a daily downtrend
    if d_trend < 0:
        assert generate_intents(ctx, DayMemory(), ONLY("SWING_CREDIT")) == []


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
    assert [leg.strike for leg in plan.legs] == [24_200.0, 24_400.0]  # ATM / +4 strikes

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


def test_swing_trend_uses_later_expiry_and_ensemble_books() -> None:
    from ai_automator.strategies.playbook import book_of

    ctx = _ctx(minutes_since_open=335, d_high20=24_050.0, d_low20=23_500.0, d_atr=200.0, dte=4)
    ((intent, _),) = generate_intents(ctx, DayMemory(), ONLY("SWING_TREND"))
    # default lets the breakout run: no fixed target, up to 10 sessions
    assert intent.min_expiry_dte == 10 and intent.target is None and intent.max_hold_days == 10
    ((capped, _),) = generate_intents(
        ctx, DayMemory(), replace(ONLY("SWING_TREND"), st_target_r=3.0)
    )
    assert capped.target == pytest.approx(24_200.0 + 3 * 200.0)
    chain = pd.concat([_chain(expiry="2026-11-30"), _chain(expiry="2026-12-08")])
    plan = build_plan_from_intent(intent, chain, pd.Timestamp(NOW))
    assert plan is not None and {leg.expiry for leg in plan.legs} == {date(2026, 12, 8)}
    # ensemble members get their own directional books so they can stack on one index
    assert {book_of(n) for n in ("SWING_TREND", "SWING_TREND_10", "SWING_TREND_55")} == {
        "directional",
        "directional10",
        "directional55",
    }


def test_premium_event_block_only_hits_positional_credit() -> None:
    late = NOW.replace(hour=15, minute=15)
    ev = [EventWindow(when=late + timedelta(hours=19), scope="MACRO", severity="HIGH")]
    p = replace(PlaybookParams(), premium_event_block_days=1)
    ctx = _ctx(
        now=late, minutes_since_open=360, dte=3, d_high20=24_050.0, d_low20=23_500.0, d_atr=200.0
    )
    ((credit, _),) = generate_intents(ctx, DayMemory(), replace(p, enabled=("SWING_CREDIT",)))
    assert any(v.startswith("C1b") for v in checklist_violations(credit, ctx, DayMemory(), ev, p))
    ((trend, _),) = generate_intents(ctx, DayMemory(), replace(p, enabled=("SWING_TREND",)))
    assert checklist_violations(trend, ctx, DayMemory(), ev, p) == []
    off = PlaybookParams()  # default off: the 2.4y test showed no benefit
    assert checklist_violations(credit, ctx, DayMemory(), ev, off) == []


def test_tracker_positional_trend_close_only_stop_and_max_hold(tmp_path) -> None:
    tracker = AdvisoryTracker(tmp_path / "t.db")

    def adv(day: int, low: float) -> StrategyAdvisory:
        return StrategyAdvisory(
            timestamp=datetime(2026, 11, day, 15, 15, tzinfo=IST),
            regime="SWING_TREND",
            underlying="NIFTY",
            should_trade=True,
            verdict_label="TAKE_TRADE",
            action="DEBIT_SPREAD",
            direction="BULLISH",
            approved_lots=1,
            invalidation_low=low,
            target_price=25_000.0,
            product="NRML",
            strategy="SWING_TREND",
            expiry="2026-12-08",
            max_hold_days=5,
            exit_days_before_expiry=1,
        )

    tracker.record_advisory(adv(23, 24_000.0), entry_spot=24_200.0)
    # an intraday wick through the stop is ignored; the 15:15 close below it exits
    assert (
        tracker.evaluate_live_alerts({"NIFTY": 23_950.0}, datetime(2026, 11, 24, 11, 0, tzinfo=IST))
        == []
    )
    alerts = tracker.evaluate_live_alerts(
        {"NIFTY": 23_950.0}, datetime(2026, 11, 24, 15, 16, tzinfo=IST)
    )
    assert [a.title.split(":")[0] for a in alerts] == ["EXIT ALERT"]
    # no partial/breakeven trail alert on positional trades; time exit after 5 sessions
    # entered Wed 25 Nov; Tue 1 Dec is only 4 NSE sessions later, Wed 2 Dec is 5
    tracker.record_advisory(adv(25, 23_000.0), entry_spot=24_200.0)
    assert (
        tracker.evaluate_live_alerts({"NIFTY": 24_700.0}, datetime(2026, 12, 1, 15, 5, tzinfo=IST))
        == []
    )
    alerts = tracker.evaluate_live_alerts(
        {"NIFTY": 24_400.0}, datetime(2026, 12, 2, 15, 5, tzinfo=IST)
    )
    assert [a.title.split(":")[0] for a in alerts] == ["POSITIONAL TIME EXIT"]
    assert "Max hold" in alerts[0].body


def test_regime_classifier_from_prior_daily_bars() -> None:
    from ai_automator.strategies.features import daily_regime_features

    idx = pd.bdate_range("2025-01-01", periods=300)
    rng = np.random.default_rng(0)
    trend = pd.DataFrame({"close": 20_000 * np.exp(np.cumsum(np.full(300, 0.004)))}, index=idx)
    chop = pd.DataFrame(
        {"close": 20_000 * np.exp(np.cumsum(rng.normal(0, 0.006, 300)) * 0.2)}, index=idx
    )
    f_up = daily_regime_features(trend)
    assert f_up["er20"] > 0.9
    assert _ctx(**f_up, spot=float(trend["close"].iloc[-1]) * 1.01).regime == "TREND_UP"
    f_chop = daily_regime_features(chop)
    ctx = _ctx(**{**f_chop, "hv_pctile": 0.5})
    assert ctx.regime == ("RANGE" if f_chop["er20"] < 0.3 else ctx.regime)
    assert _ctx(**{**f_chop, "hv_pctile": 0.95}).regime == "HIGH_VOL"
    assert _ctx().regime == "UNKNOWN"  # no daily history -> no regime trades


def test_regime_premium_strategies_and_weights() -> None:
    late = NOW.replace(hour=15, minute=15)
    exps = (date(2026, 12, 1), date(2026, 12, 8), date(2026, 12, 29))
    rng = dict(er20=0.1, sma50=24_000.0, hv20=12.0, hv_pctile=0.5)
    base = dict(now=late, minutes_since_open=360, expiries=exps, d_atr=200.0)
    ((condor, _),) = generate_intents(_ctx(**base, **rng), DayMemory(), ONLY("MONTHLY_CONDOR"))
    assert condor.structure == "iron_condor" and condor.min_expiry_dte == 33
    assert condor.exit_days_before_expiry == 7 and condor.book == "premium_m"
    assert condor.short_put < 24_200 < condor.short_call
    # not in a trend regime
    trending = {**rng, "er20": 0.5}
    assert generate_intents(_ctx(**base, **trending), DayMemory(), ONLY("MONTHLY_CONDOR")) == []
    # PANIC_PUT: high vol, below SMA50, green close -> bull put spread
    panic = dict(er20=0.4, sma50=25_000.0, hv20=30.0, hv_pctile=0.9)
    ((put, _),) = generate_intents(
        _ctx(**base, **panic, day_open=24_100.0), DayMemory(), ONLY("PANIC_PUT")
    )
    assert put.direction == PositionDirection.BULLISH and put.short_call is None
    assert put.short_put < 24_200 and put.book == "premium_v"
    red_day = _ctx(**base, **panic, day_open=24_300.0)
    assert generate_intents(red_day, DayMemory(), ONLY("PANIC_PUT")) == []
    # default weights: positional trend runs at a quarter of full risk
    p = replace(PlaybookParams(), enabled=("SWING_TREND",))
    trend_ctx = _ctx(minutes_since_open=335, d_high20=24_050.0, d_low20=23_500.0, d_atr=200.0)
    ((st, _),) = generate_intents(trend_ctx, DayMemory(), p)
    assert st.size_scale == pytest.approx(0.25)


def test_live_engine_fetches_monthly_expiry_near_close() -> None:
    from ai_automator.strategies.live_engine import RulesDecisionEngine

    exps = [date(2026, 11, 27), date(2026, 12, 1), date(2026, 12, 8), date(2026, 12, 29)]
    morning = NOW.replace(hour=10, minute=0)
    assert RulesDecisionEngine._expiries_to_fetch(exps, morning) == exps[:2]
    late = NOW.replace(hour=15, minute=0)
    assert RulesDecisionEngine._expiries_to_fetch(exps, late) == exps  # + >=7d and >=25d


def test_review_2026_11_30_switches_and_new_regime_strategies() -> None:
    late = NOW.replace(hour=15, minute=15)
    exps = (date(2026, 12, 1), date(2026, 12, 8), date(2026, 12, 29))
    base = dict(now=late, minutes_since_open=360, expiries=exps, d_atr=200.0)
    # SWING_TREND long-only: the downside breakout is skipped
    bear = _ctx(
        **base, spot=23_300.0, d_high20=24_500.0, d_low20=23_500.0, d_trend=-1, h1_trend=-1
    )
    both = replace(PlaybookParams(), enabled=("SWING_TREND",), st_long_only=False)
    ((st, _),) = generate_intents(bear, DayMemory(), both)
    assert st.direction == PositionDirection.BEARISH
    assert generate_intents(bear, DayMemory(), replace(both, st_long_only=True)) == []
    # SWING_CREDIT without the bear-call side: a daily downtrend sells nothing
    down = _ctx(minutes_since_open=335, d_trend=-1, dte=3)
    sc = replace(PlaybookParams(), enabled=("SWING_CREDIT",))
    assert generate_intents(down, DayMemory(), replace(sc, sc_bear_side=False)) == []
    assert len(generate_intents(down, DayMemory(), replace(sc, sc_bear_side=True))) == 1
    # variance-risk-premium gate: IV below realised vol -> no premium sold
    vrp = replace(sc, vrp_min_ratio=1.0)
    assert len(generate_intents(_ctx(minutes_since_open=335, dte=3, hv20=12.0), DayMemory(), vrp))
    assert generate_intents(_ctx(minutes_since_open=335, dte=3, hv20=20.0), DayMemory(), vrp) == []
    # MONTHLY_PUT: uptrend regime -> bull put spread on the 25-45 DTE expiry, own book
    up = dict(er20=0.5, sma50=23_800.0, hv20=12.0, hv_pctile=0.5)
    ((mp, viol),) = generate_intents(_ctx(**base, **up), DayMemory(), ONLY("MONTHLY_PUT"))
    assert mp.direction == PositionDirection.BULLISH and mp.short_call is None
    assert mp.short_put < 24_200 and mp.book == "premium_t" and mp.min_expiry_dte == 33
    assert viol == []
    rng = dict(er20=0.1, sma50=24_000.0, hv20=12.0, hv_pctile=0.5)
    assert generate_intents(_ctx(**base, **rng), DayMemory(), ONLY("MONTHLY_PUT")) == []
    # term-structure IV: strikes priced off the traded expiry's IV when asked
    ivs = ((date(2026, 12, 1), 30.0), (date(2026, 12, 29), 12.0))
    ctx = _ctx(**base, **up, expiry_ivs=ivs)
    ((front, _),) = generate_intents(ctx, DayMemory(), ONLY("MONTHLY_PUT"))
    term_p = replace(ONLY("MONTHLY_PUT"), rp_term_iv=True)
    ((term, _),) = generate_intents(ctx, DayMemory(), term_p)
    assert term.short_put > front.short_put  # lower IV of the traded expiry -> closer strike
    # CRASH_PUT: high vol, below SMA50, fresh 20d low, red day -> bear put debit spread
    crash = dict(
        er20=0.4, sma50=25_000.0, hv20=30.0, hv_pctile=0.9, d_low20=24_300.0,
        d_high20=25_500.0, day_open=24_400.0, dte=6,
    )
    ((cp, _),) = generate_intents(_ctx(**base, **crash), DayMemory(), ONLY("CRASH_PUT"))
    assert cp.direction == PositionDirection.BEARISH and cp.structure == "debit_spread"
    assert cp.book == "directional_c" and cp.stop_high == pytest.approx(24_400.0)
    green = _ctx(**base, **{**crash, "day_open": 24_100.0})
    assert generate_intents(green, DayMemory(), ONLY("CRASH_PUT")) == []


def test_build_context_records_atm_iv_per_expiry() -> None:
    idx15 = pd.date_range("2026-11-25 09:15", periods=60, freq="15min", tz=IST)
    bars = dict(open=24_200.0, high=24_210.0, low=24_190.0, close=24_200.0)
    c15 = pd.DataFrame(bars, index=idx15)
    now = idx15[-1].to_pydatetime() + timedelta(minutes=15)
    c5 = c15[c15.index.date == now.date()]
    chain = pd.concat([_chain(), _chain(expiry="2026-12-29").assign(iv=12.0)])
    ctx = build_context("NIFTY", now, c5, c15, c15.iloc[:0], c15.iloc[:0], chain)
    assert ctx is not None
    assert ctx.iv_for(date(2026, 11, 30)) == pytest.approx(15.0)
    assert ctx.iv_for(date(2026, 12, 29)) == pytest.approx(12.0)
    assert ctx.iv_for(date(2027, 1, 26)) is None


def test_positional_time_exits_follow_nse_sessions(tmp_path) -> None:
    from ai_automator.market_calendar import TradingCalendar, nse_calendar

    cal = nse_calendar()
    # Guru Nanak Jayanti (Tue 24 Nov 2026) is not a holding session; weekends are not either
    assert cal.sessions_in(date(2026, 11, 23), date(2026, 11, 30)) == 4
    # Sunday Budget session counts; an unpublished year still closes on Republic Day
    assert cal.is_session(date(2026, 2, 1)) and not cal.is_session(date(2027, 1, 26))
    # a bhavcopy day list overrides the holiday list inside its range
    assert not TradingCalendar(observed={date(2026, 12, 1), date(2026, 12, 3)}).is_session(
        date(2026, 12, 2)
    )

    tracker = AdvisoryTracker(tmp_path / "t.db")
    tracker.record_advisory(
        StrategyAdvisory(
            timestamp=datetime(2026, 12, 21, 15, 15, tzinfo=IST),
            regime="SWING_CREDIT",
            underlying="NIFTY",
            should_trade=True,
            verdict_label="TAKE_TRADE",
            action="CREDIT_SPREAD",
            direction="BULLISH",
            approved_lots=1,
            product="NRML",
            strategy="SWING_CREDIT",
            expiry="2026-12-28",  # Monday; Fri 25 Dec is Christmas
            max_hold_days=10,
            exit_days_before_expiry=1,
        ),
        entry_spot=24_000.0,
    )
    wed = datetime(2026, 12, 23, 15, 5, tzinfo=IST)
    assert tracker.evaluate_live_alerts({"NIFTY": 24_000.0}, wed) == []
    # "the session before expiry" is Thursday 24 Dec, not Monday's open
    thu = datetime(2026, 12, 24, 15, 5, tzinfo=IST)
    alerts = tracker.evaluate_live_alerts({"NIFTY": 24_000.0}, thu)
    assert [a.title.split(":")[0] for a in alerts] == ["POSITIONAL TIME EXIT"]
