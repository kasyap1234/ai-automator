"""Tests for reasoning_effort, bypass_screener, live context, OI/IV velocity, and 1h+OI charts."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest

from ai_automator.agents.backends import CodexCLIBackend, LLMRouter, MockLLMBackend
from ai_automator.agents.graph import DiscretionaryTradingGraph
from ai_automator.agents.schemas import (
    CritiqueOutput,
    CritiqueVerdict,
    FinalDecisionOutput,
    ProposedLeg,
    TraderProposal,
)
from ai_automator.charts.renderer import MTFChartRenderer
from ai_automator.config import AppConfig, LLMConfig, RoleModelConfig
from ai_automator.data.events import EventCalendar
from ai_automator.data.live_context import LiveContextFetcher, parse_rss_titles
from ai_automator.data.provider import IST
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.execution_models import OrderSide, PositionDirection, TradeAction
from ai_automator.interfaces.telegram import NullNotifier
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.live_runner import build_sample_smoke_recording
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
from ai_automator.scanner.engine import FnOScannerEngine


def test_codex_cli_builds_per_role_reasoning_effort_flag(tmp_path: Path) -> None:
    backend = CodexCLIBackend()
    cmd = backend.build_command(
        model="gpt-6.2-astra",
        schema_path=tmp_path / "s.json",
        out_path=tmp_path / "o.json",
        image_paths=[],
        reasoning_effort="high",
    )
    assert "-m" in cmd and "gpt-6.2-astra" in cmd
    assert 'model_reasoning_effort="high"' in cmd


@pytest.mark.asyncio
async def test_live_context_fetcher_parses_macro_and_rss() -> None:
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss><channel>
      <item><title>RBI holds repo rate steady; Nifty surges</title></item>
      <item><title>BankNifty leads intraday rally</title></item>
    </channel></rss>"""
    assert parse_rss_titles(rss_xml, limit=5) == [
        "RBI holds repo rate steady; Nifty surges",
        "BankNifty leads intraday rally",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if "finance.yahoo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "chart": {
                        "result": [
                            {
                                "meta": {
                                    "regularMarketPrice": 6050.0,
                                    "chartPreviousClose": 6000.0,
                                }
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, text=rss_xml)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fetcher = LiveContextFetcher(client=client)
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    ctx = await fetcher.fetch(now_ist=now, symbols=["NIFTY", "RELIANCE"])
    await client.aclose()

    assert len(ctx.macro_quotes) == 6
    assert ctx.macro_quotes[0].change_pct == pytest.approx(0.83)
    assert "RBI holds repo rate steady; Nifty surges" in ctx.market_headlines
    assert "RELIANCE" in ctx.symbol_headlines


@pytest.mark.asyncio
async def test_bypass_screener_flow_velocity_recent_candles_and_4panel_chart(
    tmp_path: Path,
) -> None:
    session_dir, as_of = build_sample_smoke_recording(tmp_path / "rec")
    cfg = AppConfig(
        llm=LLMConfig(
            trader=RoleModelConfig(
                backend="codex_cli", model="gpt-6.2-astra", reasoning_effort="high"
            ),
            devils_advocate=RoleModelConfig(
                backend="codex_cli", model="gpt-6.2-astra", reasoning_effort="high"
            ),
            enable_fallback=False,
        )
    )
    cfg.charts.output_dir = str(tmp_path / "charts")
    cfg.storage.sqlite_path = str(tmp_path / "state.db")
    cfg.runtime.bypass_screener = True

    provider = ParquetReplayProvider(session_dir, clock=ReplayClock(as_of))
    renderer = MTFChartRenderer(cfg.charts)
    scanner = FnOScannerEngine(provider, cfg, EventCalendar(), chart_renderer=renderer)

    # Note: NO ScreenerOutput configured -> verifies screener is bypassed!
    mock_llm = MockLLMBackend(
        responses={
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
                thesis="Direct AI #1 setup with 1h+OI chart and recent OHLCV",
            ),
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.APPROVE,
                counter_thesis="Clean structure",
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=True,
                position_size_scale=1.0,
                final_rationale="Confirmed",
            ),
        }
    )
    router = LLMRouter(cfg.llm, backends={"codex_cli": mock_llm})
    graph = DiscretionaryTradingGraph(router, bypass_screener=True)
    orch = TradingEngineOrchestrator(
        config=cfg,
        provider=provider,
        scanner=scanner,
        graph=graph,
        risk_gate=RiskGate(cfg.risk, cfg.collateral, cfg.execution),
        risk_store=RiskStateStore(cfg.storage.sqlite_path),
        notifier=NullNotifier(),
    )

    res1 = await orch.run_decision_cycle(now_ist=as_of, render_charts=True)
    assert res1.decision is not None
    assert res1.decision.final_status == "PLAN_READY"
    assert "bypassed" in res1.decision.screener.regime_rationale.lower()
    # Verify reasoning_effort propagated to Trader & Devil's Advocate
    assert all(c.reasoning_effort == "high" for c in mock_llm.calls)
    # Verify recent candles & 4-panel chart PNG were created
    assert list((tmp_path / "charts").rglob("*.png"))
    trader_call_1 = next(c for c in mock_llm.calls if c.response_model is TraderProposal)
    assert "recent_candles_15m" in trader_call_1.user_prompt
    assert "recent_candles_5m" in trader_call_1.user_prompt

    # Cycle 2 (15m later) should populate intraday_oi_iv_velocity & desk_context
    await orch.run_decision_cycle(now_ist=as_of + timedelta(minutes=15), render_charts=False)
    trader_calls = [c for c in mock_llm.calls if c.response_model is TraderProposal]
    assert len(trader_calls) == 2
    assert "lookback_minutes" in trader_calls[1].user_prompt
    assert "session_phase" in trader_calls[1].user_prompt
    assert "nifty_heavyweight_matrix" in trader_calls[1].user_prompt
    assert "implied_move_remaining_pts" in trader_calls[1].user_prompt


def test_advisory_tracker_exit_trail_target_and_scorecard(tmp_path: Path) -> None:
    from ai_automator.interfaces.telegram import StrategyAdvisory
    from ai_automator.runtime.advisory_tracker import AdvisoryTracker

    tracker = AdvisoryTracker(tmp_path / "tracker.db")
    t0 = datetime(2026, 11, 26, 10, 0, tzinfo=IST)

    adv_win = StrategyAdvisory(
        timestamp=t0,
        regime="TRENDING_BULL",
        underlying="NIFTY",
        should_trade=True,
        verdict_label="TAKE_TRADE",
        action="DEBIT_SPREAD",
        direction="BULLISH",
        approved_lots=2,
        invalidation_low=23950.0,
        target_price=24100.0,
    )
    tracker.record_advisory(adv_win, entry_spot=24000.0, auto_track=False)
    msg = tracker.mark_user_took("NIFTY")
    assert "NIFTY" in msg

    # 60%+ to target -> Trail alert once AND moves SL to breakeven (24000.0)
    trail_alerts = tracker.evaluate_live_alerts(
        {"NIFTY": 24065.0}, now_ist=t0 + timedelta(minutes=20)
    )
    assert len(trail_alerts) == 1
    assert "TRAIL ALERT" in trail_alerts[0].title
    open_after_trail = tracker.get_open_tracked(t0.date())
    assert open_after_trail[0].invalidation_low == pytest.approx(24000.0)

    # Second check at same price does not duplicate trail alert
    assert (
        tracker.evaluate_live_alerts({"NIFTY": 24070.0}, now_ist=t0 + timedelta(minutes=25))
        == []
    )

    # Target hit -> closes as WIN (+2.0R)
    tgt_alerts = tracker.evaluate_live_alerts(
        {"NIFTY": 24105.0}, now_ist=t0 + timedelta(minutes=40)
    )
    assert len(tgt_alerts) == 1
    assert "TARGET HIT" in tgt_alerts[0].title

    # Record a losing trade (SL hit -> -1.0R)
    adv_loss = StrategyAdvisory(
        timestamp=t0 + timedelta(hours=1),
        regime="CHOPPY",
        underlying="BANKNIFTY",
        should_trade=True,
        verdict_label="TAKE_TRADE",
        action="BUY_OPTION",
        direction="BEARISH",
        approved_lots=1,
        invalidation_high=52100.0,
        target_price=51800.0,
    )
    tracker.record_advisory(adv_loss, entry_spot=52000.0, auto_track=True)
    sl_alerts = tracker.evaluate_live_alerts(
        {"BANKNIFTY": 52110.0}, now_ist=t0 + timedelta(hours=1, minutes=15)
    )
    assert len(sl_alerts) == 1
    assert "SL HIT" in sl_alerts[0].title

    # An instruction is not a realized result. Score only operator-confirmed net money.
    assert tracker.get_recent_scorecard(as_of_date=t0.date()) == {}
    RiskStateStore(tmp_path / "tracker.db")
    assert tracker.confirm_closed(tgt_alerts[0].advisory_id, 500, t0, lambda state: state)
    assert tracker.confirm_closed(sl_alerts[0].advisory_id, -700, t0, lambda state: state)
    scorecard = tracker.get_recent_scorecard(as_of_date=t0.date(), lookback_days=10)
    assert scorecard["total_scored_trades"] == 2
    assert scorecard["wins"] == 1
    assert scorecard["losses"] == 1
    assert scorecard["win_rate_pct"] == pytest.approx(50.0)
    assert "DEBIT_SPREAD" in scorecard["by_action"]
    assert "TRENDING_BULL" in scorecard["by_regime"]


def test_stop_breathing_room_rejects_hair_trigger_invalidation() -> None:
    from ai_automator.agents.graph import _apply_tighter_invalidation

    # Spot=1580, atr_15m=8.0 -> min_dist = 8.0 (must be <= 1572.0)
    low, _ = _apply_tighter_invalidation(
        direction=PositionDirection.BULLISH,
        base_low=1570.0,
        base_high=None,
        sug_low=1577.0,  # Only 3 pts below spot (< 8.0) -> MUST be rejected!
        sug_high=None,
        spot_price=1580.0,
        atr_15m=8.0,
    )
    assert low == 1570.0

    # Valid structural stop at 1571.0 (9 pts below spot >= 8.0) -> accepted
    low_ok, _ = _apply_tighter_invalidation(
        direction=PositionDirection.BULLISH,
        base_low=1570.0,
        base_high=None,
        sug_low=1571.0,
        sug_high=None,
        spot_price=1580.0,
        atr_15m=8.0,
    )
    assert low_ok == 1571.0
