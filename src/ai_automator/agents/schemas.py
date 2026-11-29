"""Structured Pydantic v2 output schemas for Screener, Trader, Devil's Advocate & EOD."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai_automator.agents.tools import ToolCallRequest
from ai_automator.execution_models import OrderSide, PositionDirection, TradeAction, TradePlan


class MarketRegime(StrEnum):
    TRENDING_BULL = "TRENDING_BULL"
    TRENDING_BEAR = "TRENDING_BEAR"
    RANGE_BOUND = "RANGE_BOUND"
    CHOPPY = "CHOPPY"
    EVENT_RISK = "EVENT_RISK"


class ScreenerOutput(BaseModel):
    market_regime: MarketRegime
    regime_rationale: str
    selected_symbols: list[str] = Field(default_factory=list)
    rejected_symbols: list[str] = Field(default_factory=list)
    skip_cycle: bool = False


class ProposedLeg(BaseModel):
    symbol: str
    side: OrderSide
    ratio: int = Field(default=1, ge=1, le=5)


class TraderProposal(BaseModel):
    should_trade: bool
    underlying: str = ""
    action: TradeAction = TradeAction.NO_TRADE
    direction: PositionDirection = PositionDirection.NEUTRAL
    legs: list[ProposedLeg] = Field(default_factory=list)
    lots_cap: int = Field(
        default=50,
        ge=1,
        description=(
            "Leave at 50 so deterministic RiskGate sizes lots from the risk budget; "
            "lower only to intentionally cap size."
        ),
    )
    invalidation_price_low: float | None = None
    invalidation_price_high: float | None = None
    target_underlying_price: float | None = None
    estimated_risk_per_unit: float | None = Field(default=None, gt=0)
    estimated_reward_per_unit: float | None = Field(default=None, ge=0)
    estimated_margin_per_lot_inr: float = Field(default=50_000.0, gt=0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    thesis: str = ""


class TraderTurnOutput(BaseModel):
    mode: Literal["RESEARCH", "PROPOSE"]
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    proposals: list[TraderProposal] = Field(default_factory=list)
    reasoning: str = ""


class CritiqueVerdict(StrEnum):
    APPROVE = "APPROVE"
    VETO = "VETO"
    REDUCE_CONFIDENCE = "REDUCE_CONFIDENCE"


class CritiqueOutput(BaseModel):
    verdict: CritiqueVerdict
    risk_flags: list[str] = Field(default_factory=list)
    counter_thesis: str = ""
    suggested_tighter_invalidation_low: float | None = None
    suggested_tighter_invalidation_high: float | None = None


class FinalDecisionOutput(BaseModel):
    should_trade: bool
    position_size_scale: float = Field(
        default=1.0,
        ge=0.25,
        le=1.0,
        description=(
            "Conviction-based position size multiplier (0.25 to 1.0) applied to the "
            "RiskGate per-trade risk budget."
        ),
    )
    action: TradeAction | None = None
    legs: list[ProposedLeg] = Field(default_factory=list)
    lots_cap: int | None = Field(default=None, ge=1)
    invalidation_price_low: float | None = None
    invalidation_price_high: float | None = None
    target_underlying_price: float | None = None
    counter_argument_rebuttal: str = ""
    final_rationale: str = ""


class AgentCycleDecision(BaseModel):
    timestamp: datetime
    screener: ScreenerOutput
    proposal: TraderProposal | None = None
    proposals: list[TraderProposal] = Field(default_factory=list)
    critique: CritiqueOutput | None = None
    critiques: list[CritiqueOutput] = Field(default_factory=list)
    final_decision: FinalDecisionOutput | None = None
    final_decisions: list[FinalDecisionOutput] = Field(default_factory=list)
    trade_plan: TradePlan | None = None
    trade_plans: list[TradePlan] = Field(default_factory=list)
    research_trace: list[dict[str, Any]] = Field(default_factory=list)
    final_status: Literal["PLAN_READY", "NO_TRADE", "VETOED", "INVALID_LEGS"]
    status_reason: str = ""
    backends_used: dict[str, str] = Field(default_factory=dict)
