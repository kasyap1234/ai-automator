"""Shared Pydantic domain models for F&O market data, math, and scanner briefs."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, computed_field


class Timeframe(StrEnum):
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    D1 = "1d"


class OptionType(StrEnum):
    CE = "CE"
    PE = "PE"


class TrendState(StrEnum):
    UPTREND = "UPTREND"
    DOWNTREND = "DOWNTREND"
    RANGE = "RANGE"
    CHOPPY = "CHOPPY"


class OIBuildup(StrEnum):
    LONG_BUILDUP = "LONG_BUILDUP"
    SHORT_BUILDUP = "SHORT_BUILDUP"
    SHORT_COVERING = "SHORT_COVERING"
    LONG_UNWINDING = "LONG_UNWINDING"
    NEUTRAL = "NEUTRAL"


class EventSeverity(StrEnum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class UnderlyingUniverseItem(BaseModel):
    symbol: str
    exchange: str = "NSE"
    is_index: bool = False
    sector: str = "BROAD"
    lot_size: int = Field(default=1, ge=1)
    has_weekly_expiry: bool = False


class OptionContract(BaseModel):
    symbol: str
    underlying: str
    expiry: date
    strike: float = Field(gt=0)
    option_type: OptionType
    ltp: float = Field(ge=0)
    bid: float = Field(default=0.0, ge=0)
    ask: float = Field(default=0.0, ge=0)
    oi: int = Field(default=0, ge=0)
    oi_change: int = 0
    volume: int = Field(default=0, ge=0)
    iv: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    lot_size: int = Field(default=1, ge=1)

    @computed_field
    @property
    def mid_price(self) -> float:
        if self.bid > 0 and self.ask >= self.bid:
            return (self.bid + self.ask) / 2.0
        return self.ltp

    @computed_field
    @property
    def bid_ask_spread_pct(self) -> float:
        if self.bid <= 0 or self.ask < self.bid:
            return 100.0
        mid = (self.bid + self.ask) / 2.0
        if mid <= 0:
            return 100.0
        return ((self.ask - self.bid) / mid) * 100.0


class OptionChainSnapshot(BaseModel):
    underlying: str
    spot_price: float = Field(gt=0)
    futures_price: float | None = None
    futures_oi: int | None = None
    futures_oi_change: int | None = None
    timestamp: datetime
    expiry: date
    contracts: list[OptionContract] = Field(default_factory=list)


class EventItem(BaseModel):
    date: date
    time_ist: str = "09:15"
    title: str
    scope: str = "MACRO"
    severity: EventSeverity = EventSeverity.MEDIUM


class MarketBreadth(BaseModel):
    timestamp: datetime
    advances: int = 0
    declines: int = 0
    unchanged: int = 0
    ad_ratio: float = 1.0
    india_vix: float | None = None
    nifty_change_pct: float = 0.0
    sector_rs: dict[str, float] = Field(default_factory=dict)


class StructureLevel(BaseModel):
    price: float
    kind: str  # "RESISTANCE", "SUPPORT", "PDH", "PDL", "ORB_HIGH", "ORB_LOW", "VWAP"
    timeframe: str


class TimeframeStructure(BaseModel):
    timeframe: str
    trend: TrendState = TrendState.RANGE
    last_swing_high: float | None = None
    prev_swing_high: float | None = None
    last_swing_low: float | None = None
    prev_swing_low: float | None = None
    bos_bull: bool = False
    bos_bear: bool = False
    choch_bull: bool = False
    choch_bear: bool = False
    atr: float | None = None


class StructureSummary(BaseModel):
    spot_price: float
    mtf: dict[str, TimeframeStructure] = Field(default_factory=dict)
    mtf_alignment: str = "MIXED"
    pdh: float | None = None
    pdl: float | None = None
    pdc: float | None = None
    orb_high: float | None = None
    orb_low: float | None = None
    vwap: float | None = None
    vwap_upper_1sd: float | None = None
    vwap_lower_1sd: float | None = None
    vwap_upper_2sd: float | None = None
    vwap_lower_2sd: float | None = None
    atr_15m: float | None = None
    rvol_15m: float | None = None
    key_levels: list[StructureLevel] = Field(default_factory=list)
    triggers: list[str] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=100.0)


class StrikeOIWall(BaseModel):
    strike: float
    oi: int
    oi_change: int = 0


class DerivativesSummary(BaseModel):
    futures_basis: float | None = None
    futures_basis_pct: float | None = None
    futures_oi_buildup: OIBuildup = OIBuildup.NEUTRAL
    call_oi_wall: StrikeOIWall | None = None
    put_oi_wall: StrikeOIWall | None = None
    top_oi_change_strikes: list[dict[str, float | int | str]] = Field(default_factory=list)
    pcr_oi: float | None = None
    pcr_volume: float | None = None
    max_pain: float | None = None
    atm_iv: float | None = None
    hv_20d: float | None = None
    iv_hv_spread: float | None = None
    vol_regime: str = "UNKNOWN"
    atm_straddle_price: float | None = None
    implied_move_remaining_pts: float | None = None
    implied_move_remaining_pct: float | None = None
    iv_skew: float | None = None
    triggers: list[str] = Field(default_factory=list)
    score: float = Field(default=0.0, ge=0.0, le=100.0)


class RelativeStrengthSummary(BaseModel):
    intraday_change_pct: float = 0.0
    rs_vs_nifty: float = 0.0
    rs_vs_sector: float = 0.0
    multiday_rs_5d: float | None = None
    score: float = Field(default=0.0, ge=0.0, le=100.0)


class LiquidityGateResult(BaseModel):
    passed: bool
    reason: str
    atm_strike: float | None = None
    avg_atm_spread_pct: float | None = None
    liquid_menu: list[OptionContract] = Field(default_factory=list)


class CandidateBrief(BaseModel):
    universe_item: UnderlyingUniverseItem
    selected_expiry: date
    dte: int = Field(ge=0)
    structure: StructureSummary
    derivatives: DerivativesSummary
    relative_strength: RelativeStrengthSummary
    liquidity: LiquidityGateResult
    composite_score: float = Field(ge=0.0, le=100.0)
    triggers: list[str] = Field(default_factory=list)
    upcoming_events: list[EventItem] = Field(default_factory=list)
    chart_paths: dict[str, str] = Field(default_factory=dict)
    recent_candles_1h: list[dict[str, Any]] = Field(default_factory=list)
    recent_candles_15m: list[dict[str, Any]] = Field(default_factory=list)
    recent_candles_5m: list[dict[str, Any]] = Field(default_factory=list)


class UniverseRadarRow(BaseModel):
    symbol: str
    sector: str
    is_index: bool = False
    intraday_change_pct: float = 0.0
    mtf_alignment: str = "MIXED"
    vwap_distance_atr: float | None = None
    rvol: float | None = None
    pcr_oi: float | None = None
    liquid: bool = False
    composite_score: float = 0.0


class ScanReport(BaseModel):
    timestamp: datetime
    mode: str
    breadth: MarketBreadth
    universe_scanned: int
    liquidity_passed: int
    shortlisted: list[CandidateBrief] = Field(default_factory=list)
    rejected_liquidity: dict[str, str] = Field(default_factory=dict)
    radar_buckets: dict[str, list[str]] = Field(default_factory=dict)
    universe_radar: list[UniverseRadarRow] = Field(default_factory=list)
