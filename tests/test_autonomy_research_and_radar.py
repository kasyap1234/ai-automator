"""Tests for Multi-Bucket F&O Radar and Active Tool-Calling Research Loop."""

from __future__ import annotations

from datetime import datetime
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
    TraderTurnOutput,
)
from ai_automator.agents.tools import ResearchToolbox, ToolCallRequest
from ai_automator.charts.renderer import MTFChartRenderer
from ai_automator.config import AppConfig
from ai_automator.data.events import EventCalendar
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.execution_models import DailyRiskState, OrderSide, PositionDirection, TradeAction
from ai_automator.runtime.live_runner import build_sample_smoke_recording
from ai_automator.scanner.engine import FnOScannerEngine


@pytest.mark.asyncio
async def test_multi_bucket_radar_and_active_research_multi_proposal(tmp_path: Path) -> None:
    session_dir, as_of = build_sample_smoke_recording(tmp_path / "rec")
    cfg = AppConfig()
    cfg.scanner.top_n_candidates = 1  # Hide HDFCBANK from top-1 so Trader discovers it via tools
    cfg.charts.output_dir = str(tmp_path / "charts")

    provider = ParquetReplayProvider(session_dir, clock=ReplayClock(as_of))
    renderer = MTFChartRenderer(cfg.charts)
    scanner = FnOScannerEngine(provider, cfg, EventCalendar(), renderer)
    report = await scanner.run_scan(as_of=as_of, render_charts=True)

    # Radar buckets & full-universe radar populated across all 5 scanned symbols
    assert len(report.universe_radar) == 5
    assert "indices" in report.radar_buckets
    assert "momentum_breakout" in report.radar_buckets
    assert "mean_reversion" in report.radar_buckets
    assert "vol_squeeze_range" in report.radar_buckets

    # Verify HDFCBANK is NOT in initial top-2 shortlist, so Trader MUST discover it via tools
    initial_syms = {b.universe_item.symbol for b in report.shortlisted}
    assert "HDFCBANK" not in initial_syms
    first_sym = report.shortlisted[0].universe_item.symbol

    toolbox = ResearchToolbox(scanner=scanner, config=cfg, scan_report=report, as_of=as_of)

    # Script Trader to run 1 RESEARCH step (inspect HDFCBANK + BANKING peers), then PROPOSE 2 trades
    mock_llm = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="Broad strength",
                selected_symbols=list(initial_syms),
                skip_cycle=False,
            ),
            TraderTurnOutput: [
                TraderTurnOutput(
                    mode="RESEARCH",
                    tool_calls=[
                        ToolCallRequest(tool="inspect_symbol", arguments={"symbol": "HDFCBANK"}),
                        ToolCallRequest(tool="get_sector_peers", arguments={"sector": "BANKING"}),
                        ToolCallRequest(
                            tool="search_universe",
                            arguments={"min_change_pct": 0.1, "liquid_only": True},
                        ),
                    ],
                    reasoning="Checking HDFCBANK banking confirmation outside top-2 shortlist",
                ),
                TraderTurnOutput(
                    mode="PROPOSE",
                    proposals=[
                        TraderProposal(
                            should_trade=True,
                            underlying="HDFCBANK",
                            action=TradeAction.STRADDLE,
                            direction=PositionDirection.NEUTRAL,
                            legs=[
                                ProposedLeg(symbol="HDFCBANK_1740_CE", side=OrderSide.BUY),
                                ProposedLeg(symbol="HDFCBANK_1740_PE", side=OrderSide.BUY),
                            ],
                            estimated_reward_per_unit=120.0,
                            estimated_margin_per_lot_inr=30_000.0,
                            thesis="Long Straddle on HDFCBANK discovered via inspect_symbol",
                        ),
                        TraderProposal(
                            should_trade=True,
                            underlying="NIFTY",
                            action=TradeAction.IRON_CONDOR,
                            direction=PositionDirection.NEUTRAL,
                            legs=[
                                ProposedLeg(symbol="NIFTY_24100_CE", side=OrderSide.SELL),
                                ProposedLeg(symbol="NIFTY_24200_CE", side=OrderSide.BUY),
                                ProposedLeg(symbol="NIFTY_23900_PE", side=OrderSide.SELL),
                                ProposedLeg(symbol="NIFTY_23800_PE", side=OrderSide.BUY),
                            ],
                            estimated_margin_per_lot_inr=35_000.0,
                            thesis="Iron Condor on NIFTY",
                        ),
                    ],
                    reasoning="Proposing HDFCBANK Straddle + NIFTY Iron Condor",
                ),
            ],
            CritiqueOutput: [
                CritiqueOutput(verdict=CritiqueVerdict.APPROVE, counter_thesis="Good vol setup"),
                CritiqueOutput(verdict=CritiqueVerdict.APPROVE, counter_thesis="Well hedged wings"),
            ],
            FinalDecisionOutput: [
                FinalDecisionOutput(
                    should_trade=True,
                    position_size_scale=1.0,
                    final_rationale="Take HDFCBANK",
                ),
                FinalDecisionOutput(
                    should_trade=True,
                    position_size_scale=0.75,
                    final_rationale="Take NIFTY",
                ),
            ],
        }
    )

    cfg.llm.enable_fallback = False
    router = LLMRouter(cfg.llm, backends={"codex_cli": mock_llm})
    graph = DiscretionaryTradingGraph(router, max_research_steps=3, max_proposals_per_cycle=2)

    decision = await graph.run_cycle(
        scan_report=report,
        active_positions=[],
        daily_state=DailyRiskState(trading_date=as_of.date()),
        now_ist=as_of,
        research_toolbox=toolbox,
    )

    assert decision.final_status == "PLAN_READY"
    assert len(decision.research_trace) == 3
    assert "HDFCBANK" in toolbox.discovered_briefs
    assert len(decision.trade_plans) == 2
    assert {p.underlying for p in decision.trade_plans} == {"HDFCBANK", "NIFTY"}
    assert first_sym in initial_syms


@pytest.mark.asyncio
async def test_research_budget_prevents_infinite_loop(tmp_path: Path) -> None:
    session_dir, as_of = build_sample_smoke_recording(tmp_path / "rec")
    cfg = AppConfig()
    provider = ParquetReplayProvider(session_dir, clock=ReplayClock(as_of))
    scanner = FnOScannerEngine(provider, cfg, EventCalendar())
    report = await scanner.run_scan(as_of=as_of, render_charts=False)
    toolbox = ResearchToolbox(scanner=scanner, config=cfg, scan_report=report, as_of=as_of)

    # Trader keeps returning RESEARCH past max_research_steps=1 -> terminates cleanly as NO_TRADE
    mock_llm = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.RANGE_BOUND,
                regime_rationale="OK",
                selected_symbols=["NIFTY"],
                skip_cycle=False,
            ),
            TraderTurnOutput: [
                TraderTurnOutput(
                    mode="RESEARCH",
                    tool_calls=[
                        ToolCallRequest(tool="get_recent_candles", arguments={"symbol": "NIFTY"})
                    ],
                ),
                TraderTurnOutput(
                    mode="RESEARCH",
                    tool_calls=[
                        ToolCallRequest(tool="compare_expiries", arguments={"symbol": "NIFTY"})
                    ],
                    reasoning="Still unsure",
                ),
            ],
        }
    )
    cfg.llm.enable_fallback = False
    graph = DiscretionaryTradingGraph(
        LLMRouter(cfg.llm, backends={"codex_cli": mock_llm}),
        max_research_steps=1,
    )
    decision = await graph.run_cycle(
        report,
        [],
        DailyRiskState(trading_date=datetime.now().date()),
        now_ist=as_of,
        research_toolbox=toolbox,
    )
    assert decision.final_status == "NO_TRADE"
    assert len(decision.research_trace) == 1


class _SlowConcurrencyProbe(MockLLMBackend):
    """Mock that sleeps on critique/final calls and records peak in-flight concurrency."""

    def __init__(self, *args, delay: float = 0.2, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.delay = delay
        self.in_flight = 0
        self.peak: dict[str, int] = {}

    async def generate_structured(self, req):
        import asyncio

        name = req.response_model.__name__
        if name not in {"CritiqueOutput", "FinalDecisionOutput"}:
            return await super().generate_structured(req)
        out = await super().generate_structured(req)  # pop in call order
        self.in_flight += 1
        self.peak[name] = max(self.peak.get(name, 0), self.in_flight)
        await asyncio.sleep(self.delay)
        self.in_flight -= 1
        return out


@pytest.mark.asyncio
async def test_critiques_and_final_decisions_run_concurrently_in_order(tmp_path: Path) -> None:
    session_dir, as_of = build_sample_smoke_recording(tmp_path / "rec")
    cfg = AppConfig()
    cfg.scanner.top_n_candidates = 5
    provider = ParquetReplayProvider(session_dir, clock=ReplayClock(as_of))
    report = await FnOScannerEngine(provider, cfg, EventCalendar(), None).run_scan(
        as_of=as_of, render_charts=False
    )
    syms = [b.universe_item.symbol for b in report.shortlisted][:2]
    assert len(syms) == 2

    def _proposal(sym: str) -> TraderProposal:
        brief = next(b for b in report.shortlisted if b.universe_item.symbol == sym)
        leg = brief.liquidity.liquid_menu[0]
        return TraderProposal(
            should_trade=True,
            underlying=sym,
            action=TradeAction.BUY_OPTION,
            direction=PositionDirection.BULLISH,
            legs=[ProposedLeg(symbol=leg.symbol, side=OrderSide.BUY)],
            invalidation_price_low=brief.structure.spot_price * 0.99,
            target_underlying_price=brief.structure.spot_price * 1.02,
            thesis=f"{sym} long",
        )

    probe = _SlowConcurrencyProbe(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="x",
                selected_symbols=syms,
            ),
            TraderTurnOutput: TraderTurnOutput(
                mode="PROPOSE", proposals=[_proposal(s) for s in syms]
            ),
            CritiqueOutput: [
                CritiqueOutput(verdict=CritiqueVerdict.APPROVE, counter_thesis=f"ok {s}")
                for s in syms
            ],
            FinalDecisionOutput: [
                FinalDecisionOutput(should_trade=True, final_rationale=f"take {s}") for s in syms
            ],
        },
        delay=0.3,
    )
    cfg.llm.enable_fallback = False
    graph = DiscretionaryTradingGraph(
        LLMRouter(cfg.llm, backends={"codex_cli": probe}), max_proposals_per_cycle=2
    )
    import time

    scanner = FnOScannerEngine(provider, cfg, EventCalendar(), None)
    toolbox = ResearchToolbox(scanner=scanner, config=cfg, scan_report=report, as_of=as_of)
    t0 = time.perf_counter()
    decision = await graph.run_cycle(
        scan_report=report,
        active_positions=[],
        daily_state=DailyRiskState(trading_date=as_of.date()),
        now_ist=as_of,
        research_toolbox=toolbox,
    )
    elapsed = time.perf_counter() - t0

    assert probe.peak == {"CritiqueOutput": 2, "FinalDecisionOutput": 2}
    assert elapsed < 4 * 0.3  # sequential would be >= 4 * delay
    assert [c.counter_thesis for c in decision.critiques] == [f"ok {s}" for s in syms]
    assert [d.final_rationale for d in decision.final_decisions] == [f"take {s}" for s in syms]
