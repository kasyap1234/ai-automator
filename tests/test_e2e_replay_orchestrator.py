"""End-to-end Historical Replay test for the 2-AI Debate + Telegram Advisory pipeline."""

from __future__ import annotations

from pathlib import Path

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
from ai_automator.config import AppConfig
from ai_automator.data.events import EventCalendar
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.execution_models import OrderSide, PositionDirection, TradeAction
from ai_automator.interfaces.telegram import NullNotifier
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.live_runner import build_sample_smoke_recording
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
from ai_automator.runtime.replay_runner import HistoricalReplayRunner
from ai_automator.scanner.engine import FnOScannerEngine


@pytest.mark.asyncio
async def test_e2e_historical_replay_full_session(tmp_path: Path) -> None:
    session_dir, as_of = build_sample_smoke_recording(tmp_path / "rec")
    cfg = AppConfig()
    cfg.storage.sqlite_path = str(tmp_path / "state.db")
    cfg.llm.enable_fallback = False

    provider = ParquetReplayProvider(session_dir, clock=ReplayClock(as_of))
    scanner = FnOScannerEngine(provider, cfg, EventCalendar(), chart_renderer=None)
    mock_llm = MockLLMBackend(
        responses={
            ScreenerOutput: [
                ScreenerOutput(
                    market_regime=MarketRegime.TRENDING_BULL,
                    regime_rationale="Trend up",
                    selected_symbols=["NIFTY"],
                    skip_cycle=False,
                ),
                ScreenerOutput(
                    market_regime=MarketRegime.CHOPPY,
                    regime_rationale="Midday chop",
                    selected_symbols=[],
                    skip_cycle=True,
                ),
            ],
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
                confidence=0.85,
                thesis="ORB breakout debit spread",
            ),
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.APPROVE,
                counter_thesis="Clean R:R",
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=True,
                position_size_scale=1.0,
                final_rationale="Clean breakout confirmed after counter-argument check",
            ),
        }
    )
    router = LLMRouter(cfg.llm, backends={"codex_cli": mock_llm})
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
    runner = HistoricalReplayRunner(provider=provider, orchestrator=orch, config=cfg)
    summary = await runner.run_session(
        trading_date=as_of.date(),
        render_charts=False,
        skip_outside_entry_window=True,
    )

    assert summary.bars_processed > 0
    assert summary.cycles_run >= 1
    assert summary.take_trade_count >= 1
    assert len(notifier.advisories) == summary.take_trade_count
