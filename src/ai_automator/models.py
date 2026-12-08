"""Shared Pydantic domain models for F&O market data and events."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, computed_field


class Timeframe(StrEnum):
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    D1 = "1d"


class OptionType(StrEnum):
    CE = "CE"
    PE = "PE"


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
