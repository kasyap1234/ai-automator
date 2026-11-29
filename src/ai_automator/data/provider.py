"""Abstract interface for live and historical-replay market data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

from ai_automator.models import (
    MarketBreadth,
    OptionChainSnapshot,
    Timeframe,
    UnderlyingUniverseItem,
)

IST = ZoneInfo("Asia/Kolkata")


def ensure_ist_datetime(value: datetime | str) -> datetime:
    """Normalize a datetime or ISO string to timezone-aware Asia/Kolkata datetime."""
    if isinstance(value, str):
        dt = datetime.fromisoformat(value)
    else:
        dt = value
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


class MarketDataProvider(ABC):
    """Common async contract for OpenAlgo live data and Parquet replay data."""

    mode: str = "unknown"

    @abstractmethod
    async def get_fno_universe(self) -> list[UnderlyingUniverseItem]:
        """Return all F&O underlyings (indices + stocks)."""

    @abstractmethod
    async def get_candles(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        limit: int = 200,
        as_of: datetime | None = None,
    ) -> pd.DataFrame:
        """Return OHLCV(+OI) DataFrame indexed by IST timestamp ascending."""

    @abstractmethod
    async def get_available_expiries(
        self,
        underlying: str,
        as_of: datetime | None = None,
    ) -> list[date]:
        """Return sorted available option expiry dates for an underlying."""

    @abstractmethod
    async def get_option_chain(
        self,
        underlying: str,
        expiry: date,
        as_of: datetime | None = None,
    ) -> OptionChainSnapshot | None:
        """Return the latest option chain snapshot at or before as_of."""

    @abstractmethod
    async def get_market_breadth(
        self,
        as_of: datetime | None = None,
    ) -> MarketBreadth | None:
        """Return pre-recorded or live market breadth snapshot if available."""

    @abstractmethod
    async def ping(self) -> bool:
        """Check connectivity / readiness of the data source."""
