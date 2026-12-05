"""Domain models for trade plans, risk verdicts, order execution, and reconciliation."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from ai_automator.models import OptionType


class TradeAction(StrEnum):
    BUY_OPTION = "BUY_OPTION"
    DEBIT_SPREAD = "DEBIT_SPREAD"
    CREDIT_SPREAD = "CREDIT_SPREAD"
    IRON_FLY = "IRON_FLY"
    IRON_CONDOR = "IRON_CONDOR"
    STRADDLE = "STRADDLE"
    STRANGLE = "STRANGLE"
    BUTTERFLY = "BUTTERFLY"
    BACKSPREAD = "BACKSPREAD"
    CALENDAR = "CALENDAR"
    CUSTOM_DEFINED_RISK = "CUSTOM_DEFINED_RISK"
    MANAGE = "MANAGE"
    EXIT = "EXIT"
    NO_TRADE = "NO_TRADE"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderPriceType(StrEnum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class OrderState(StrEnum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    COMPLETE = "COMPLETE"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class PositionDirection(StrEnum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


class ManagementActionType(StrEnum):
    TIGHTEN_STOP = "TIGHTEN_STOP"
    PARTIAL_BOOK = "PARTIAL_BOOK"
    EARLY_EXIT = "EARLY_EXIT"
    MORPH_POSITION = "MORPH_POSITION"


class TradeLeg(BaseModel):
    symbol: str
    exchange: Literal["NFO", "BFO"] = "NFO"
    underlying: str
    expiry: date
    strike: float = Field(gt=0)
    option_type: OptionType
    side: OrderSide
    lot_size: int = Field(ge=1)
    ratio: int = Field(default=1, ge=1, le=5)
    reference_price: float = Field(gt=0)
    bid: float = Field(default=0.0, ge=0)
    ask: float = Field(default=0.0, ge=0)
    delta: float | None = None  # per-unit option delta at entry (alerts: est. P&L at stop)


class TradePlan(BaseModel):
    plan_id: str
    underlying: str
    sector: str = "BROAD"
    is_index: bool = False
    action: TradeAction
    direction: PositionDirection
    legs: list[TradeLeg] = Field(default_factory=list)
    lots_cap: int = Field(default=50, ge=1)
    invalidation_price_low: float | None = None
    invalidation_price_high: float | None = None
    target_underlying_price: float | None = None
    estimated_risk_per_unit: float | None = Field(default=None, gt=0)
    estimated_reward_per_unit: float | None = Field(default=None, ge=0)
    estimated_margin_per_lot_inr: float = Field(gt=0)
    position_size_scale: float = Field(default=1.0, gt=0.0, le=1.0)
    product: Literal["MIS", "NRML"] = "MIS"  # NRML = positional (held overnight)
    book: str = ""  # strategy family slot (rules engine); "" = legacy one-slot-per-underlying
    strategy: str = ""  # rules-engine strategy name ("" for legacy/AI plans)
    # Undefined-risk (naked short) plans only: the per-unit loss at the strategy's premium stop,
    # used as the risk for sizing and R:R. The gate accepts such plans only for strategies in
    # risk.naked_strategies (docs/strategy-review-round3-2026-12-05.md).
    naked_risk_per_unit: float | None = Field(default=None, gt=0)
    thesis: str = ""
    devils_advocate_notes: str = ""
    final_decision_notes: str = ""


class AccountMarginSnapshot(BaseModel):
    timestamp: datetime
    cash_balance_inr: float = 0.0
    liquidbees_value_inr: float = Field(default=0.0, ge=0)
    niftybees_value_inr: float = Field(default=0.0, ge=0)
    effective_collateral_inr: float | None = Field(default=None, ge=0)
    utilized_margin_inr: float = Field(default=0.0, ge=0)


class PositionLeg(BaseModel):
    symbol: str
    exchange: Literal["NFO", "BFO"] = "NFO"
    underlying: str
    expiry: date
    strike: float = Field(gt=0)
    option_type: OptionType
    side: OrderSide  # BUY = long leg, SELL = short leg
    lot_size: int = Field(ge=1)
    lots: int = Field(ge=1)
    ratio: int = Field(default=1, ge=1, le=5)
    avg_entry_price: float = Field(ge=0)
    order_id: str = ""


class ActivePosition(BaseModel):
    position_id: str
    plan_id: str
    underlying: str
    sector: str = "BROAD"
    is_index: bool = False
    action: TradeAction
    direction: PositionDirection
    lots: int = Field(ge=1)
    legs: list[PositionLeg] = Field(default_factory=list)
    invalidation_price_low: float | None = None
    invalidation_price_high: float | None = None
    target_underlying_price: float | None = None
    max_loss_cap_inr: float = Field(gt=0)
    margin_used_inr: float = Field(ge=0)
    opened_at: datetime
    product: Literal["MIS", "NRML"] = "MIS"
    book: str = ""
    status: Literal["OPEN", "CLOSED"] = "OPEN"
    realized_pnl_inr: float = 0.0


class DailyRiskState(BaseModel):
    trading_date: date
    realized_pnl_inr: float = 0.0
    unrealized_pnl_inr: float = 0.0
    advisory_unrealized_pnl_inr: float = 0.0  # conservative quote-based loss, not broker MTM
    consecutive_losses: int = Field(default=0, ge=0)
    kill_switch_active: bool = False
    kill_switch_reason: str = ""
    global_pause_until: datetime | None = None
    symbol_attempts: dict[str, int] = Field(default_factory=dict)
    symbol_cooldown_until: dict[str, datetime] = Field(default_factory=dict)


class RiskVerdict(BaseModel):
    approved: bool
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    approved_lots: int = 0
    max_loss_cap_inr: float = 0.0
    estimated_margin_inr: float = 0.0
    computed_rr: float | None = None
    size_multiplier_applied: float = 1.0


class OrderRequest(BaseModel):
    symbol: str
    exchange: Literal["NFO", "BFO"] = "NFO"
    side: OrderSide
    quantity: int = Field(gt=0)
    price_type: OrderPriceType = OrderPriceType.LIMIT
    price: float = Field(default=0.0, ge=0)
    product: Literal["MIS"] = "MIS"
    market_protection_pct: float = Field(default=0.0, ge=0.0, le=10.0)
    tag: str = ""


class OrderAck(BaseModel):
    order_id: str
    status: OrderState
    message: str = ""


class OrderStatusSnapshot(BaseModel):
    order_id: str
    symbol: str
    side: OrderSide
    requested_qty: int
    filled_qty: int
    avg_price: float
    status: OrderState
    message: str = ""


class QuoteTick(BaseModel):
    symbol: str
    bid: float = Field(ge=0)
    ask: float = Field(ge=0)
    ltp: float = Field(ge=0)
    tick_size: float = Field(default=0.05, gt=0)


class BrokerPosition(BaseModel):
    symbol: str
    exchange: str = "NFO"
    net_qty: int
    avg_price: float = 0.0
    product: str = "MIS"


class LegExecutionResult(BaseModel):
    symbol: str
    side: OrderSide
    requested_qty: int
    filled_qty: int
    avg_price: float
    order_id: str = ""
    attempts: int = 1
    status: OrderState
    message: str = ""


class ExecutionReport(BaseModel):
    plan_id: str
    underlying: str
    status: Literal["FILLED", "UNWOUND", "FAILED"]
    timestamp: datetime
    leg_results: list[LegExecutionResult] = Field(default_factory=list)
    unwind_results: list[LegExecutionResult] = Field(default_factory=list)
    realized_pnl_inr: float = 0.0
    alert_message: str = ""


class ExitSignal(BaseModel):
    position_id: str
    underlying: str
    reason: str
    urgent: bool
    trigger_price: float | None = None
    unrealized_pnl_inr: float = 0.0


class ManagementAction(BaseModel):
    position_id: str
    action_type: ManagementActionType
    new_invalidation_price_low: float | None = None
    new_invalidation_price_high: float | None = None
    new_max_loss_cap_inr: float | None = None
    close_lots: int | None = None
    add_legs: list[TradeLeg] = Field(default_factory=list)
    close_leg_symbols: list[str] = Field(default_factory=list)
    reason: str = ""


class ManagementVerdict(BaseModel):
    accepted: bool
    reason: str
    updated_invalidation_low: float | None = None
    updated_invalidation_high: float | None = None
    updated_max_loss_cap_inr: float | None = None
    close_lots: int | None = None
    updated_legs: list[PositionLeg] | None = None


class ReconciliationItem(BaseModel):
    symbol: str
    local_net_qty: int
    broker_net_qty: int
    status: Literal[
        "MATCHED",
        "QTY_MISMATCH",
        "ORPHAN_ON_BROKER",
        "CLOSED_EXTERNALLY",
    ]
    note: str = ""


class ReconciliationReport(BaseModel):
    timestamp: datetime
    is_clean: bool
    items: list[ReconciliationItem] = Field(default_factory=list)
