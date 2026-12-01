"""Tests for FeedWatchdog (08:55 ping, >30s outage) and Telegram advisory notifications."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest

from ai_automator.agents.backends import LLMRouter, MockLLMBackend
from ai_automator.agents.graph import DiscretionaryTradingGraph
from ai_automator.agents.schemas import (
    CritiqueOutput,
    CritiqueVerdict,
    FinalDecisionOutput,
    MarketRegime,
    ProposedLeg,
    ScreenerOutput,
    TraderProposal,
)
from ai_automator.config import AppConfig, RuntimeConfig, TelegramConfig
from ai_automator.data.events import EventCalendar
from ai_automator.data.provider import IST
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.execution_models import OrderSide, PositionDirection, TradeAction
from ai_automator.interfaces.telegram import (
    NullNotifier,
    StrategyAdvisory,
    TelegramNotifier,
    format_strategy_advisory,
)
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.live_runner import build_sample_smoke_recording
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
from ai_automator.runtime.watchdog import FeedWatchdog
from ai_automator.scanner.engine import FnOScannerEngine


def test_watchdog_premarket_disconnect_and_recovery() -> None:
    wd = FeedWatchdog(RuntimeConfig(premarket_ping_ist="08:55", feed_disconnect_alert_seconds=30))
    t_early = datetime(2026, 11, 26, 8, 50, tzinfo=IST)
    assert wd.evaluate(t_early, feed_ok=True) == []

    # 08:55 pre-market check fires once per day
    t_ping = datetime(2026, 11, 26, 8, 55, tzinfo=IST)
    ev1 = wd.evaluate(t_ping, feed_ok=True)
    assert [e.kind for e in ev1] == ["PREMARKET_CHECK"]
    assert wd.evaluate(t_ping + timedelta(minutes=1), feed_ok=True) == []

    # Brief 10s glitch does not fire disconnect alert
    t_fail = datetime(2026, 11, 26, 10, 0, 0, tzinfo=IST)
    assert wd.evaluate(t_fail, feed_ok=False) == []
    assert wd.evaluate(t_fail + timedelta(seconds=10), feed_ok=False) == []

    # Reaching >=30s fires FEED_DISCONNECTED once
    ev_disc = wd.evaluate(t_fail + timedelta(seconds=31), feed_ok=False)
    assert [e.kind for e in ev_disc] == ["FEED_DISCONNECTED"]
    assert wd.evaluate(t_fail + timedelta(seconds=45), feed_ok=False) == []

    # Feed returns -> FEED_RECOVERED fires
    ev_rec = wd.evaluate(t_fail + timedelta(seconds=60), feed_ok=True)
    assert [e.kind for e in ev_rec] == ["FEED_RECOVERED"]


@pytest.mark.asyncio
async def test_telegram_notifier_auth_and_commands() -> None:
    requests_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.url.path, request.content.decode("utf-8", errors="ignore")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    notifier = TelegramNotifier(
        config=TelegramConfig(enabled=True),
        bot_token="fake-token",
        chat_id="999001",
        client=client,
    )

    await notifier.send_alert("Feed Alert", "Upstox disconnected", urgent=True)
    assert any(path.endswith("/sendMessage") for path, _ in requests_seen)

    # Unauthorized chat_id rejected
    unauth = await notifier.handle_incoming("111111", "/pause", {"pause": lambda: "paused"})
    assert unauth == "UNAUTHORIZED"

    # Authorized /pause command
    res_pause = await notifier.handle_incoming("999001", "/pause", {"pause": lambda: "paused"})
    assert res_pause == "paused"
    # P&L confirmation takes an exact ID and signed rupee amount; authorization first.
    confirmations = []
    handlers = {"closed": lambda args: confirmations.append(args) or "confirmed"}
    assert await notifier.handle_incoming("111111", "/closed 12 -2600", handlers) == "UNAUTHORIZED"
    assert confirmations == []
    assert await notifier.handle_incoming("999001", "/closed 12 -2600", handlers) == "confirmed"
    assert confirmations == ["12 -2600"]
    # group chats (negative ids) address commands as /cmd@BotName
    group = TelegramNotifier(TelegramConfig(enabled=True), bot_token="t", chat_id="-1001234")
    assert (
        await group.handle_incoming(-1001234, "/pause@MyAlertsBot", {"pause": lambda: "ok"}) == "ok"
    )
    await group.close()
    await client.aclose()


@pytest.mark.asyncio
async def test_telegram_strategy_advisory_formatting_and_dispatch(tmp_path: Path) -> None:
    requests_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.url.path, request.content.decode("utf-8", errors="ignore")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 2}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    notifier = TelegramNotifier(
        config=TelegramConfig(enabled=True),
        bot_token="fake-token",
        chat_id="999001",
        client=client,
    )
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    chart = tmp_path / "nifty_adv.png"
    chart.write_bytes(b"png-bytes")

    take_adv = StrategyAdvisory(
        timestamp=now,
        regime="TRENDING_BULL",
        underlying="NIFTY",
        should_trade=True,
        verdict_label="TAKE_TRADE",
        action="DEBIT_SPREAD",
        direction="BULLISH",
        legs_summary=["BUY NIFTY_24000_CE @ 150.00", "SELL NIFTY_24200_CE @ 70.00"],
        approved_lots=4,
        total_quantity=100,
        position_size_scale=0.75,
        max_loss_cap_inr=8000.0,
        estimated_margin_inr=100_000.0,
        computed_rr=1.5,
        invalidation_low=23960.0,
        target_price=24200.0,
        initial_thesis="15m BOS bull call spread",
        counter_argument="24200 Call OI wall nearby",
        risk_flags=["OI_WALL"],
        rebuttal="24200 is our short leg cap",
        final_decision_rationale="Take trade at 0.75x size",
        chart_path=str(chart),
    )
    formatted = format_strategy_advisory(take_adv)
    assert "TAKE TRADE — NIFTY" in formatted
    assert "4 lot(s)" in formatted
    assert "0.75x" in formatted
    assert "AI #1 Initial Idea" in formatted
    assert "AI #2 Counter-Argument" in formatted
    assert "AI #1 Final Call" in formatted

    await notifier.send_strategy_advisory(take_adv)
    assert any(path.endswith("/sendPhoto") for path, _ in requests_seen)

    no_trade_adv = StrategyAdvisory(
        timestamp=now,
        regime="CHOPPY",
        underlying="NIFTY",
        should_trade=False,
        verdict_label="NO_TRADE_AFTER_DEBATE",
        action="BUY_OPTION",
        direction="BULLISH",
        initial_thesis="Early breakout attempt",
        counter_argument="Extended 2.6 ATR above VWAP before event",
        final_decision_rationale="Standing down after counter-argument",
    )
    await notifier.send_strategy_advisory(no_trade_adv)
    assert any(path.endswith("/sendMessage") and "NO TRADE" in body for path, body in requests_seen)
    await client.aclose()


@pytest.mark.asyncio
async def test_orchestrator_advisory_mode_broadcasts_debate_without_executing(
    tmp_path: Path,
) -> None:
    session_dir, as_of = build_sample_smoke_recording(tmp_path / "rec")
    cfg = AppConfig()
    cfg.storage.sqlite_path = str(tmp_path / "adv.db")
    cfg.llm.enable_fallback = False

    def _make_orch(mock: MockLLMBackend) -> tuple[TradingEngineOrchestrator, NullNotifier]:
        provider = ParquetReplayProvider(session_dir, clock=ReplayClock(as_of))
        scanner = FnOScannerEngine(provider, cfg, EventCalendar(), chart_renderer=None)
        router = LLMRouter(cfg.llm, backends={"codex_cli": mock})
        notifier = NullNotifier()
        orch = TradingEngineOrchestrator(
            config=cfg,
            provider=provider,
            scanner=scanner,
            graph=DiscretionaryTradingGraph(router),
            risk_gate=RiskGate(cfg.risk, cfg.collateral, cfg.execution),
            risk_store=RiskStateStore(cfg.storage.sqlite_path),
            notifier=notifier,
        )
        return orch, notifier

    # 1. TAKE TRADE advisory: sends Telegram advisory with sizing
    mock_take = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="Trend up",
                selected_symbols=["NIFTY"],
                skip_cycle=False,
            ),
            TraderProposal: TraderProposal(
                should_trade=True,
                underlying="NIFTY",
                action=TradeAction.DEBIT_SPREAD,
                direction=PositionDirection.BULLISH,
                legs=[
                    ProposedLeg(symbol="NIFTY_24000_CE", side=OrderSide.BUY),
                    ProposedLeg(symbol="NIFTY_24200_CE", side=OrderSide.SELL),
                ],
                invalidation_price_low=23950.0,
                target_underlying_price=24200.0,
                estimated_margin_per_lot_inr=25_000.0,
                thesis="Bullish debit spread",
            ),
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.REDUCE_CONFIDENCE,
                counter_thesis="Watch 24200 call wall",
                risk_flags=["CALL_WALL"],
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=True,
                position_size_scale=0.5,
                counter_argument_rebuttal="Spread caps risk at 24200",
                final_rationale="Take half size",
            ),
        }
    )
    orch1, notif1 = _make_orch(mock_take)
    res1 = await orch1.run_decision_cycle(now_ist=as_of, render_charts=False)
    assert len(res1.advisories) == 1
    assert len(notif1.advisories) == 1
    assert notif1.advisories[0].should_trade is True
    assert notif1.advisories[0].verdict_label == "TAKE_TRADE"
    assert notif1.advisories[0].approved_lots >= 1
    assert notif1.advisories[0].position_size_scale == 0.5

    # Verify session memory recorded cycle 1 and feeds into cycle 2 prompts
    await orch1.run_decision_cycle(now_ist=as_of + timedelta(minutes=15), render_charts=False)
    assert len(orch1._session_memory) == 2
    second_cycle_trader_calls = [c for c in mock_take.calls if c.response_model is TraderProposal]
    assert len(second_cycle_trader_calls) == 2
    assert "TAKE_TRADE" in second_cycle_trader_calls[1].user_prompt

    # 2. NO TRADE after counter-argument: sends NO_TRADE_AFTER_DEBATE advisory
    mock_stand_down = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="Trend up",
                selected_symbols=["NIFTY"],
                skip_cycle=False,
            ),
            TraderProposal: TraderProposal(
                should_trade=True,
                underlying="NIFTY",
                action=TradeAction.DEBIT_SPREAD,
                direction=PositionDirection.BULLISH,
                legs=[
                    ProposedLeg(symbol="NIFTY_24000_CE", side=OrderSide.BUY),
                    ProposedLeg(symbol="NIFTY_24200_CE", side=OrderSide.SELL),
                ],
                invalidation_price_low=23950.0,
                target_underlying_price=24200.0,
                estimated_margin_per_lot_inr=25_000.0,
                thesis="Bullish debit spread",
            ),
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.VETO,
                counter_thesis="Major RBI event in 10 minutes",
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=False,
                final_rationale="Standing down due to imminent RBI event",
            ),
        }
    )
    orch2, notif2 = _make_orch(mock_stand_down)
    await orch2.run_decision_cycle(now_ist=as_of, render_charts=False)
    assert len(notif2.advisories) == 1
    assert notif2.advisories[0].should_trade is False
    assert notif2.advisories[0].verdict_label == "NO_TRADE_AFTER_DEBATE"

    # 3. Screener skips / no initial proposal: zero Telegram messages (no spam)
    mock_empty = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.CHOPPY,
                regime_rationale="No edge",
                selected_symbols=[],
                skip_cycle=True,
            ),
        }
    )
    orch3, notif3 = _make_orch(mock_empty)
    await orch3.run_decision_cycle(now_ist=as_of, render_charts=False)
    assert notif3.advisories == []
