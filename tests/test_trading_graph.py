"""Tests for LangGraph Screener -> Trader -> Devil's Advocate discretionary brain."""

from __future__ import annotations

from datetime import date, datetime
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
from ai_automator.config import CollateralConfig, ExecutionConfig, LLMConfig, RiskConfig
from ai_automator.data.provider import IST
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    DailyRiskState,
    OrderSide,
    PositionDirection,
    TradeAction,
)
from ai_automator.models import (
    CandidateBrief,
    DerivativesSummary,
    LiquidityGateResult,
    MarketBreadth,
    OptionContract,
    OptionType,
    RelativeStrengthSummary,
    ScanReport,
    StructureSummary,
    UnderlyingUniverseItem,
)
from ai_automator.risk.gate import RiskGate


def _sample_scan_report(tmp_path: Path) -> ScanReport:
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    exp = date(2026, 12, 3)
    chart_png = tmp_path / "nifty_mtf.png"
    chart_png.write_bytes(b"fake-png")

    c_long = OptionContract(
        symbol="NIFTY_24000_CE",
        underlying="NIFTY",
        expiry=exp,
        strike=24000.0,
        option_type=OptionType.CE,
        ltp=150.0,
        bid=149.5,
        ask=150.5,
        oi=250_000,
        volume=40_000,
        delta=0.52,
        lot_size=25,
    )
    c_short = OptionContract(
        symbol="NIFTY_24200_CE",
        underlying="NIFTY",
        expiry=exp,
        strike=24200.0,
        option_type=OptionType.CE,
        ltp=70.0,
        bid=69.5,
        ask=70.5,
        oi=320_000,
        volume=35_000,
        delta=0.28,
        lot_size=25,
    )
    brief = CandidateBrief(
        universe_item=UnderlyingUniverseItem(
            symbol="NIFTY",
            is_index=True,
            sector="INDEX",
            lot_size=25,
            has_weekly_expiry=True,
        ),
        selected_expiry=exp,
        dte=7,
        structure=StructureSummary(spot_price=24020.0, mtf_alignment="STRONG_BULLISH", score=82.0),
        derivatives=DerivativesSummary(pcr_oi=1.35, max_pain=24000.0, score=75.0),
        relative_strength=RelativeStrengthSummary(
            intraday_change_pct=0.65, rs_vs_nifty=0.0, rs_vs_sector=0.0, score=60.0
        ),
        liquidity=LiquidityGateResult(
            passed=True,
            reason="OK",
            atm_strike=24000.0,
            avg_atm_spread_pct=0.5,
            liquid_menu=[c_long, c_short],
        ),
        composite_score=78.5,
        triggers=["BOS_BULL_15m", "ORB_BREAKOUT_UP"],
        chart_paths={"mtf": str(chart_png)},
    )
    return ScanReport(
        timestamp=now,
        mode="replay",
        breadth=MarketBreadth(
            timestamp=now, advances=130, declines=50, ad_ratio=2.6, india_vix=13.4
        ),
        universe_scanned=3,
        liquidity_passed=1,
        shortlisted=[brief],
    )


def _router_with_mock(mock: MockLLMBackend) -> LLMRouter:
    return LLMRouter(
        llm_cfg=LLMConfig(enable_fallback=False),
        backends={"codex_cli": mock},
    )


@pytest.mark.asyncio
async def test_graph_happy_path_hydrates_plan_and_passes_risk_gate(tmp_path: Path) -> None:
    report = _sample_scan_report(tmp_path)
    now = report.timestamp
    mock = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="Strong breadth + MTF alignment",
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
                invalidation_price_low=23920.0,
                target_underlying_price=24200.0,
                estimated_margin_per_lot_inr=25_000.0,
                confidence=0.84,
                thesis="Bull Call spread into 24200 call wall",
            ),
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.APPROVE,
                risk_flags=["Watch 24200 Call OI wall"],
                counter_thesis="Could stall near 24200",
                # Tighter than 23920 -> MUST be applied
                suggested_tighter_invalidation_low=23960.0,
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=True,
                position_size_scale=1.0,
                counter_argument_rebuttal="24200 is our short strike target anyway",
                final_rationale="Proceeding with Bull Call spread and tighter stop",
            ),
        }
    )
    graph = DiscretionaryTradingGraph(_router_with_mock(mock))
    state = DailyRiskState(trading_date=now.date())

    decision = await graph.run_cycle(report, [], state, lessons=["Wait for 15m BOS"], now_ist=now)
    assert decision.final_status == "PLAN_READY"
    assert decision.trade_plan is not None
    assert decision.trade_plan.invalidation_price_low == 23960.0
    assert [leg.strike for leg in decision.trade_plan.legs] == [24000.0, 24200.0]

    # Verify hydrated TradePlan feeds straight into Milestone 2 RiskGate
    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    account = AccountMarginSnapshot(
        timestamp=now, liquidbees_value_inr=700_000.0, niftybees_value_inr=300_000.0
    )
    verdict = gate.evaluate_entry(decision.trade_plan, account, state, [], now)
    assert verdict.approved is True
    assert verdict.approved_lots >= 1


@pytest.mark.asyncio
async def test_graph_skips_choppy_market_and_handles_veto_and_hallucinated_legs(
    tmp_path: Path,
) -> None:
    report = _sample_scan_report(tmp_path)
    now = report.timestamp
    state = DailyRiskState(trading_date=now.date())

    # 1. Screener skip_cycle=True -> Trader must NOT be called
    mock_skip = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.CHOPPY,
                regime_rationale="Inside-day chop",
                selected_symbols=[],
                skip_cycle=True,
            )
        }
    )
    dec_skip = await DiscretionaryTradingGraph(_router_with_mock(mock_skip)).run_cycle(
        report, [], state, now_ist=now
    )
    assert dec_skip.final_status == "NO_TRADE"
    assert len(mock_skip.calls) == 1

    # 2. Devil's Advocate VETO
    mock_veto = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="OK",
                selected_symbols=["NIFTY"],
                skip_cycle=False,
            ),
            TraderProposal: TraderProposal(
                should_trade=True,
                underlying="NIFTY",
                action=TradeAction.BUY_OPTION,
                direction=PositionDirection.BULLISH,
                legs=[ProposedLeg(symbol="NIFTY_24000_CE", side=OrderSide.BUY)],
                invalidation_price_low=23950.0,
                estimated_margin_per_lot_inr=20_000.0,
                thesis="Momentum buy",
            ),
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.VETO,
                counter_thesis="Extended 2.5 ATR above VWAP before RBI event",
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=False,
                final_rationale="Agreeing with counter-argument: too extended pre-RBI",
            ),
        }
    )
    dec_veto = await DiscretionaryTradingGraph(_router_with_mock(mock_veto)).run_cycle(
        report, [], state, now_ist=now
    )
    assert dec_veto.final_status == "VETOED"
    assert dec_veto.trade_plan is None

    # 3. Hallucinated option symbol not in liquid_menu -> INVALID_LEGS & wider stop ignored
    mock_bad_leg = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="OK",
                selected_symbols=["NIFTY"],
                skip_cycle=False,
            ),
            TraderProposal: TraderProposal(
                should_trade=True,
                underlying="NIFTY",
                action=TradeAction.BUY_OPTION,
                direction=PositionDirection.BULLISH,
                legs=[ProposedLeg(symbol="NIFTY_99999_CE", side=OrderSide.BUY)],
                invalidation_price_low=23950.0,
                estimated_margin_per_lot_inr=20_000.0,
                thesis="Hallucinated strike",
            ),
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.APPROVE,
                suggested_tighter_invalidation_low=23800.0,  # wider, would be ignored
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=True,
                position_size_scale=1.0,
                final_rationale="Proceeding",
            ),
        }
    )
    dec_bad = await DiscretionaryTradingGraph(_router_with_mock(mock_bad_leg)).run_cycle(
        report, [], state, now_ist=now
    )
    assert dec_bad.final_status == "INVALID_LEGS"
    assert dec_bad.trade_plan is None


@pytest.mark.asyncio
async def test_final_synthesis_weighs_counter_argument_and_scales_position_size(
    tmp_path: Path,
) -> None:
    """AI #1 weighs its proposal + AI #2 counter-argument, overrides with 0.5x size scale."""
    report = _sample_scan_report(tmp_path)
    now = report.timestamp
    state = DailyRiskState(trading_date=now.date())

    def _build_mock(size_scale: float) -> MockLLMBackend:
        return MockLLMBackend(
            responses={
                ScreenerOutput: ScreenerOutput(
                    market_regime=MarketRegime.TRENDING_BULL,
                    regime_rationale="Bullish trend",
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
                    invalidation_price_low=23920.0,
                    target_underlying_price=24200.0,
                    estimated_margin_per_lot_inr=25_000.0,
                    confidence=0.82,
                    thesis="15m BOS bull call spread",
                ),
                CritiqueOutput: CritiqueOutput(
                    verdict=CritiqueVerdict.VETO,
                    risk_flags=["Call OI building at 24200"],
                    counter_thesis="Midday resistance near 24200 could cap upside",
                    suggested_tighter_invalidation_low=23955.0,
                ),
                FinalDecisionOutput: FinalDecisionOutput(
                    should_trade=True,
                    position_size_scale=size_scale,
                    invalidation_price_low=23970.0,
                    counter_argument_rebuttal="24200 is our short leg; structure remains intact",
                    final_rationale="Take trade at reduced size with tighter stop at 23970",
                ),
            }
        )

    gate = RiskGate(RiskConfig(), CollateralConfig(), ExecutionConfig())
    account = AccountMarginSnapshot(
        timestamp=now, liquidbees_value_inr=700_000.0, niftybees_value_inr=300_000.0
    )

    dec_full = await DiscretionaryTradingGraph(_router_with_mock(_build_mock(1.0))).run_cycle(
        report, [], state, now_ist=now
    )
    dec_half = await DiscretionaryTradingGraph(_router_with_mock(_build_mock(0.5))).run_cycle(
        report, [], state, now_ist=now
    )

    assert dec_full.final_status == "PLAN_READY"
    assert dec_half.final_status == "PLAN_READY"
    assert dec_full.trade_plan is not None and dec_half.trade_plan is not None
    assert dec_half.trade_plan.position_size_scale == 0.5
    assert dec_half.trade_plan.invalidation_price_low == 23970.0
    assert "reduced size" in dec_half.trade_plan.final_decision_notes

    v_full = gate.evaluate_entry(dec_full.trade_plan, account, state, [], now)
    v_half = gate.evaluate_entry(dec_half.trade_plan, account, state, [], now)
    assert v_full.approved is True and v_half.approved is True
    assert v_half.approved_lots < v_full.approved_lots
    assert any("0.50x" in w for w in v_half.warnings)
