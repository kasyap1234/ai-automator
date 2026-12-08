"""Regression tests for the pre-deployment review fixes on the live alerting path."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd
import pytest
from test_rules_playbook import NOW, ONLY, _chain, _ctx

from ai_automator.backtest.engine import build_plan_from_intent
from ai_automator.config import RuntimeConfig, TelegramConfig, UpstoxConfig
from ai_automator.data.provider import IST
from ai_automator.data.upstox_provider import UpstoxDataProvider
from ai_automator.interfaces.telegram import (
    StrategyAdvisory,
    TelegramNotifier,
    format_strategy_advisory,
    md_escape,
)
from ai_automator.runtime.advisory_tracker import AdvisoryTracker
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
from ai_automator.runtime.watchdog import FeedWatchdog
from ai_automator.strategies.live_engine import RulesDecisionEngine
from ai_automator.strategies.playbook import DayMemory, PlaybookParams, generate_intents


def _credit_advisory(**kw) -> StrategyAdvisory:
    base = dict(
        timestamp=datetime(2026, 11, 26, 14, 50, tzinfo=IST),
        regime="PANIC_PUT",
        underlying="NIFTY",
        should_trade=True,
        verdict_label="TAKE_TRADE",
        action="CREDIT_SPREAD",
        direction="BULLISH",
        approved_lots=2,
        invalidation_low=23_500.0,
        product="NRML",
        strategy="PANIC_PUT",
        expiry="2026-12-08",
        initial_thesis="High-vol selloff pausing; regime HIGH_VOL, IV 22.0, DTE 12",
        exit_plan="Book at 50% of credit, or exit if loss hits 2.0x credit",
        legs=[
            {"symbol": "NIFTY_23300_PE", "side": "BUY", "option_type": "PE", "strike": 23_300.0},
            {"symbol": "NIFTY_23500_PE", "side": "SELL", "option_type": "PE", "strike": 23_500.0},
        ],
        entry_credit=40.0,
        premium_target_pct=0.5,
        premium_stop_mult=2.0,
        exit_days_before_expiry=2,
        max_hold_days=20,
    )
    base.update(kw)
    return StrategyAdvisory(**base)


def test_md_escape_and_rules_advisory_has_no_unbalanced_markdown() -> None:
    assert md_escape("regime HIGH_VOL *x* `y` [z") == "regime HIGH\\_VOL \\*x\\* \\`y\\` \\[z"
    text = format_strategy_advisory(_credit_advisory())
    assert "HIGH\\_VOL" in text  # an unescaped "_" made Telegram reject PANIC_PUT alerts
    assert "`PANIC_PUT`" in text  # strategy name sits in a code span
    assert "book when cost to close <= 20.00" in text and "stop when >= 120.00" in text


@pytest.mark.asyncio
async def test_telegram_falls_back_to_plain_text_on_markdown_rejection() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        if "parse_mode" in body:
            return httpx.Response(400, json={"ok": False, "description": "can't parse entities"})
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tg = TelegramNotifier(TelegramConfig(enabled=True), bot_token="t", chat_id="1", client=client)
    await tg.send_strategy_advisory(_credit_advisory())
    assert len(sent) == 2 and "parse_mode" not in sent[1]
    await client.aclose()


@pytest.mark.asyncio
async def test_telegram_retries_transient_errors() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(502)
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tg = TelegramNotifier(TelegramConfig(enabled=True), bot_token="t", chat_id="1", client=client)
    tg.retry_backoff_seconds = 0.0
    await tg.send_alert("FEED_DISCONNECTED", "x")
    assert calls["n"] == 2
    await client.aclose()


def _q(bid: float, ask: float) -> SimpleNamespace:
    return SimpleNamespace(bid=bid, ask=ask, ltp=(bid + ask) / 2)


def test_tracker_premium_target_and_stop(tmp_path) -> None:
    tracker = AdvisoryTracker(tmp_path / "t.db")
    tracker.record_advisory(_credit_advisory(), entry_spot=24_000.0)
    (open_adv,) = tracker.get_open_tracked()
    assert open_adv.tracks_premium and open_adv.entry_credit == 40.0
    t = datetime(2026, 11, 27, 11, 0, tzinfo=IST)
    # cost to close 30 (< 50% captured): hold
    hold = {"NIFTY_23300_PE": _q(9.0, 10.0), "NIFTY_23500_PE": _q(38.0, 39.0)}
    assert tracker.evaluate_live_alerts({"NIFTY": 24_000.0}, t, leg_quotes=hold) == []
    # cost to close 19 (> 50% of the 40 credit captured): book
    win = {"NIFTY_23300_PE": _q(5.0, 6.0), "NIFTY_23500_PE": _q(23.0, 24.0)}
    (alert,) = tracker.evaluate_live_alerts({"NIFTY": 24_100.0}, t, leg_quotes=win)
    assert alert.title.startswith("PREMIUM TARGET")
    assert tracker.get_open_tracked()[0].status == "EXIT_REQUESTED"
    assert tracker.get_open_tracked()[0].outcome == ""

    tracker.record_advisory(_credit_advisory(), entry_spot=24_000.0)
    # cost to close 121 (loss 81 >= 2 x 40 credit): stop, even with spot above the short
    loss = {"NIFTY_23300_PE": _q(60.0, 61.0), "NIFTY_23500_PE": _q(180.0, 181.0)}
    (alert,) = tracker.evaluate_live_alerts({"NIFTY": 23_600.0}, t, leg_quotes=loss)
    assert alert.title == "EXIT ALERT: NIFTY PREMIUM STOP" and alert.urgent


@pytest.mark.parametrize(
    "leg,bid,ask",
    [
        ("NIFTY_23300_PE", 11, 10),  # crossed long-wing quote
        ("NIFTY_23300_PE", float("nan"), 10),
        ("NIFTY_23500_PE", 0, 0),  # short leg with no ask: cost to close unknown
        ("NIFTY_23500_PE", 10, 0),
    ],
)
def test_missing_or_invalid_depth_does_not_create_premium_profit(tmp_path, leg, bid, ask):
    tracker = AdvisoryTracker(tmp_path / "t.db")
    ident = tracker.record_advisory(_credit_advisory(), 24_000)
    t = datetime(2026, 11, 27, 11, 0, tzinfo=IST)
    quotes = {
        "NIFTY_23300_PE": SimpleNamespace(bid=0.5, ask=1, ltp=1),
        "NIFTY_23500_PE": SimpleNamespace(bid=10, ask=11, ltp=10),
    }
    quotes[leg] = SimpleNamespace(bid=bid, ask=ask, ltp=5)
    assert tracker.evaluate_live_alerts({}, t, leg_quotes=quotes) == []
    adv = tracker.get_advisory(ident)
    assert adv.status == "OPEN" and adv.est_pnl_inr is None
    # Even if all market data is missing, the expiry-day clock exit must be emitted.
    expiry_ident = tracker.record_advisory(_credit_advisory(expiry="2026-11-27"), 24_000)
    (alert,) = tracker.evaluate_live_alerts({}, t, leg_quotes=quotes)
    assert alert.advisory_id == expiry_ident and alert.title.startswith("POSITIONAL TIME EXIT")
    adv = tracker.get_advisory(expiry_ident)
    assert adv.status == "EXIT_REQUESTED" and adv.exit_spot is None and adv.outcome == ""


@pytest.mark.parametrize("ask", [0, 10])
def test_long_wing_without_bid_is_worth_zero_not_a_blocker(tmp_path, ask):
    """A far wing nobody bids is worth 0 to close; it must not switch the take-profit off."""
    tracker = AdvisoryTracker(tmp_path / "t.db")
    ident = tracker.record_advisory(_credit_advisory(), 24_000)
    t = datetime(2026, 11, 27, 11, 0, tzinfo=IST)
    quotes = {
        "NIFTY_23300_PE": SimpleNamespace(bid=0, ask=ask, ltp=5),
        "NIFTY_23500_PE": SimpleNamespace(bid=10, ask=11, ltp=10),
    }
    # credit 40, cost to close 11 (wing at 0): 29 >= 50% of credit
    (alert,) = tracker.evaluate_live_alerts({}, t, leg_quotes=quotes)
    assert alert.title.startswith("PREMIUM TARGET")
    assert tracker.get_advisory(ident).status == "EXIT_REQUESTED"


def test_overdue_intraday_exposure_is_never_silently_closed(tmp_path):
    tracker = AdvisoryTracker(tmp_path / "t.db")
    ident = tracker.record_advisory(_credit_advisory(product="MIS"), 24_000)
    t = datetime(2026, 11, 27, 9, 20, tzinfo=IST)
    assert tracker.close_stale_intraday(t.date()) == 1
    assert tracker.get_open_tracked(t.date())[0].advisory_id == ident
    (alert,) = tracker.evaluate_live_alerts({}, t)
    assert alert.title.startswith("EOD SQUAREOFF")
    assert tracker.get_advisory(ident).status == "EXIT_REQUESTED"


def test_swing_trend_target_also_judged_on_close(tmp_path) -> None:
    tracker = AdvisoryTracker(tmp_path / "t.db")
    tracker.record_advisory(
        _credit_advisory(
            regime="SWING_TREND",
            strategy="SWING_TREND",
            action="DEBIT_SPREAD",
            target_price=24_600.0,
            invalidation_low=23_800.0,
            legs=[],
            entry_credit=None,
            premium_target_pct=None,
            premium_stop_mult=None,
        ),
        entry_spot=24_000.0,
    )
    noon = datetime(2026, 11, 27, 12, 0, tzinfo=IST)
    assert tracker.evaluate_live_alerts({"NIFTY": 24_650.0}, noon) == []
    close = datetime(2026, 11, 27, 15, 16, tzinfo=IST)
    (alert,) = tracker.evaluate_live_alerts({"NIFTY": 24_650.0}, close)
    assert alert.title.startswith("TARGET HIT")


def test_entry_credit_from_bid_ask() -> None:
    ctx = _ctx(minutes_since_open=335, d_trend=0, dte=3)
    ((condor, _),) = generate_intents(ctx, DayMemory(), ONLY("SWING_CREDIT"))
    plan = build_plan_from_intent(condor, _chain(), pd.Timestamp(NOW))
    credit = TradingEngineOrchestrator._entry_credit(plan)
    mid_credit = sum(
        (leg.reference_price if leg.side.value == "SELL" else -leg.reference_price)
        for leg in plan.legs
    )
    # chain half-spread is 0.5 on each of 4 legs: market-order credit is 2.0 below mid
    assert credit == pytest.approx(mid_credit - 2.0, abs=0.02)


def test_live_engine_fetches_swing_trend_expiry() -> None:
    eng = RulesDecisionEngine(provider=None, params=PlaybookParams())  # type: ignore[arg-type]
    late = NOW.replace(hour=15, minute=0)  # Nov 26
    exps = [
        date(2026, 11, 27),
        date(2026, 12, 1),
        date(2026, 12, 8),
        date(2026, 12, 15),
        date(2026, 12, 29),
    ]
    picks = RulesDecisionEngine._expiries_to_fetch(exps, late, eng._min_dtes())
    # Dec 8 is the first >= 10 days out (SWING_TREND) and >= 7 days (PANIC_PUT)
    assert date(2026, 12, 8) in picks and date(2026, 12, 29) in picks


def test_watchdog_quiet_outside_market_hours() -> None:
    wd = FeedWatchdog(RuntimeConfig(feed_disconnect_alert_seconds=30))
    night = datetime(2026, 11, 26, 23, 0, tzinfo=IST)
    assert wd.evaluate(night, feed_ok=False) == []
    assert wd.evaluate(night.replace(minute=5), feed_ok=False) == []  # no 2am pager
    sat = datetime(2026, 11, 28, 9, 0, tzinfo=IST)
    assert wd.evaluate(sat, feed_ok=True) == []  # no weekend pre-market ping


@pytest.mark.asyncio
async def test_upstox_batch_quotes_and_per_expiry_lots(tmp_path: Path) -> None:
    # relative to today: the default lot is the nearest *unexpired* expiry's
    base = datetime.now(tz=IST).replace(hour=15, minute=30, second=0, microsecond=0)
    near_dt, far_dt = base + timedelta(days=5), base + timedelta(days=60)
    near = int(near_dt.timestamp() * 1000)
    far = int(far_dt.timestamp() * 1000)
    rows = [
        {
            "segment": "NSE_FO",
            "instrument_type": "CE",
            "instrument_key": "NSE_FO|1",
            "trading_symbol": "NIFTY 24000 CE 01 DEC 26",
            "underlying_symbol": "NIFTY",
            "expiry": near,
            "lot_size": 75,
        },
        {
            "segment": "NSE_FO",
            "instrument_type": "PE",
            "instrument_key": "NSE_FO|2",
            "trading_symbol": "NIFTY 24000 PE 26 JAN 27",
            "underlying_symbol": "NIFTY",
            "expiry": far,
            "lot_size": 65,
        },
    ]
    gz = gzip.compress(json.dumps(rows).encode())

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("NSE.json.gz"):
            return httpx.Response(200, content=gz)
        assert request.url.params["instrument_key"] == "NSE_FO|1,NSE_FO|2"
        return httpx.Response(
            200,
            json={
                "status": "success",
                "data": {
                    "NSE_FO:A": {
                        "instrument_token": "NSE_FO|1",
                        "last_price": 101.0,
                        "depth": {"buy": [{"price": 100.5}], "sell": [{"price": 101.5}]},
                    },
                    "NSE_FO:B": {
                        "instrument_token": "NSE_FO|2",
                        "last_price": 50.0,
                        "depth": {"buy": [], "sell": []},
                    },
                },
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    prov = UpstoxDataProvider(
        UpstoxConfig(
            instruments_url="https://mock.upstox/NSE.json.gz",
            instruments_cache_path=str(tmp_path / "i.json.gz"),
        ),
        access_token="x",
        client=client,
    )
    quotes = await prov.get_quotes(["NIFTY 24000 CE 01 DEC 26", "NIFTY 24000 PE 26 JAN 27"])
    ce = quotes["NIFTY 24000 CE 01 DEC 26"]
    assert (ce.bid, ce.ask) == (100.5, 101.5)
    missing = quotes["NIFTY 24000 PE 26 JAN 27"]
    assert missing.bid == missing.ask == 0.0  # LTP is not an executable market
    assert missing.ltp == 50.0
    assert prov._lot_by_expiry[("NIFTY", far_dt.date())] == 65
    assert prov._lot_sizes["NIFTY"] == 75  # nearest expiry's lot is the default
    await client.aclose()


def test_no_untested_trail_alert_on_rules_intraday_trades(tmp_path) -> None:
    tracker = AdvisoryTracker(tmp_path / "t.db")
    for strategy in ("TREND_ORB", ""):
        tracker.record_advisory(
            _credit_advisory(
                regime=strategy or "TRENDING_BULL",
                strategy=strategy,
                underlying="BANKNIFTY" if strategy else "NIFTY",
                action="DEBIT_SPREAD",
                product="MIS",
                invalidation_low=23_900.0,
                target_price=24_200.0,
                legs=[],
                entry_credit=None,
            ),
            entry_spot=24_000.0,
        )
    t = datetime(2026, 11, 26, 11, 0, tzinfo=IST)
    alerts = tracker.evaluate_live_alerts({"NIFTY": 24_150.0, "BANKNIFTY": 24_150.0}, t)
    # only the AI advisory gets the 60%-to-target trail; the backtested playbook holds
    assert [a.underlying for a in alerts] == ["NIFTY"]
    assert alerts[0].title.startswith("TRAIL ALERT")


def test_small_account_min_one_lot_within_hard_cap() -> None:
    from ai_automator.config import CollateralConfig, ExecutionConfig, RiskConfig
    from ai_automator.execution_models import AccountMarginSnapshot, DailyRiskState
    from ai_automator.risk.gate import RiskGate

    # 8-strike spread: its one-lot cost sits between the scaled budget and the 7% cap
    params = replace(ONLY("TREND_ORB"), trend_width_steps=8)
    ((debit, _),) = generate_intents(_ctx(), DayMemory(), params)
    plan = build_plan_from_intent(debit, _chain(), pd.Timestamp(NOW))
    plan = plan.model_copy(update={"position_size_scale": 0.2})
    acct = AccountMarginSnapshot(
        timestamp=NOW, cash_balance_inr=400_000.0, liquidbees_value_inr=0, niftybees_value_inr=0
    )
    state = DailyRiskState(trading_date=NOW.date())
    base = dict(
        max_risk_per_trade_pct=7.0,
        max_daily_drawdown_pct=10.5,
        min_risk_reward=0.5,
        max_charges_to_reward_pct=50.0,
    )
    risk_lot = (plan.legs[0].ask - plan.legs[1].bid) * 65
    assert 400_000 * 0.07 * 0.2 < risk_lot < 400_000 * 0.07  # over budget, under the 7% cap

    off = RiskGate(RiskConfig(**base), CollateralConfig(), ExecutionConfig())
    assert not off.evaluate_entry(plan, acct, state, [], NOW).approved  # backtested default

    on = RiskGate(
        RiskConfig(**base, min_one_lot_max_risk_pct=7.0), CollateralConfig(), ExecutionConfig()
    )
    v = on.evaluate_entry(plan, acct, state, [], NOW)
    assert v.approved and v.approved_lots == 1
    assert v.max_loss_cap_inr == pytest.approx(risk_lot, abs=1)
    assert any(w.startswith("MIN_LOT") for w in v.warnings)

    tight = RiskGate(
        RiskConfig(**base, min_one_lot_max_risk_pct=1.0), CollateralConfig(), ExecutionConfig()
    )
    assert not tight.evaluate_entry(plan, acct, state, [], NOW).approved  # 1 lot > 1% cap

    text = format_strategy_advisory(
        _credit_advisory(risk_flags=[w for w in v.warnings if w.startswith("MIN_LOT")])
    )
    assert "Sizing:" in text


@pytest.mark.asyncio
async def test_entry_is_not_resent_after_a_read_timeout_but_alerts_retry():
    """A read timeout may come after Telegram delivered the entry: raise (the orchestrator
    marks it ENTRY_UNCONFIRMED) instead of sending a second trade card. Errors before any
    connection was made, and alerts in general, are still retried."""
    calls: list[str] = []
    fail_with: list[Exception] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if fail_with:
            raise fail_with.pop(0)
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tg = TelegramNotifier(TelegramConfig(enabled=True), bot_token="t", chat_id="1", client=client)
    tg.retry_backoff_seconds = 0.0

    fail_with[:] = [httpx.ReadTimeout("lost reply")]
    with pytest.raises(httpx.ReadTimeout):
        await tg.send_strategy_advisory(_credit_advisory())
    assert len(calls) == 1

    calls.clear()
    fail_with[:] = [httpx.ConnectError("no route")]
    await tg.send_strategy_advisory(_credit_advisory())
    assert len(calls) == 2

    calls.clear()
    fail_with[:] = [httpx.ReadTimeout("lost reply")]
    await tg.send_alert("Exit", "close it", urgent=True)
    assert len(calls) == 2
    await client.aclose()
