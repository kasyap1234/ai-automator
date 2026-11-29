"""Lightweight async fetcher for live global macro cues and Indian market news headlines."""

from __future__ import annotations

import asyncio
import json
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx
from pydantic import BaseModel, Field

from ai_automator.data.provider import IST

logger = logging.getLogger(__name__)

MACRO_TICKERS: dict[str, str] = {
    "SP500_FUT": "ES=F",
    "NASDAQ_FUT": "NQ=F",
    "WTI_CRUDE": "CL=F",
    "USDINR": "INR=X",
    "US10Y": "^TNX",
    "INDIA_VIX": "^INDIAVIX",
}


class MacroQuote(BaseModel):
    label: str
    symbol: str
    price: float
    change_pct: float


class LiveMarketContext(BaseModel):
    fetched_at: datetime
    macro_quotes: list[MacroQuote] = Field(default_factory=list)
    market_headlines: list[str] = Field(default_factory=list)
    symbol_headlines: dict[str, list[str]] = Field(default_factory=dict)
    fii_dii_summary: dict[str, Any] = Field(default_factory=dict)


def parse_rss_titles(xml_text: str, limit: int = 8) -> list[str]:
    """Parse headline titles from an RSS XML payload without external dependencies."""
    titles: list[str] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return titles
    for item in root.findall(".//item"):
        title_el = item.find("title")
        if title_el is not None and title_el.text:
            clean = " ".join(title_el.text.split()).strip()
            if clean and clean not in titles:
                titles.append(clean)
            if len(titles) >= limit:
                break
    return titles


class LiveContextFetcher:
    """Fetches global macro cues & RSS market headlines with short timeouts and 5m caching."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        cache_ttl_seconds: int = 300,
        timeout_seconds: float = 4.0,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=timeout_seconds,
            headers={"User-Agent": "Mozilla/5.0 (ai-automator/1.0)"},
            follow_redirects=True,
        )
        self.cache_ttl = timedelta(seconds=cache_ttl_seconds)
        self._cached_at: datetime | None = None
        self._cached_context: LiveMarketContext | None = None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _fetch_yahoo_quote(self, label: str, ticker: str) -> MacroQuote | None:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(ticker)}"
        try:
            resp = await self._client.get(url, params={"interval": "1d", "range": "2d"})
            resp.raise_for_status()
            data = resp.json()
            meta = data["chart"]["result"][0]["meta"]
            price = float(meta.get("regularMarketPrice") or 0.0)
            prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or 0.0)
            if price <= 0:
                return None
            chg_pct = ((price - prev) / prev * 100.0) if prev > 0 else 0.0
            return MacroQuote(
                label=label,
                symbol=ticker,
                price=round(price, 3),
                change_pct=round(chg_pct, 2),
            )
        except Exception:
            return None

    async def _fetch_rss(self, query: str, limit: int = 6) -> list[str]:
        url = (
            f"https://news.google.com/rss/search?q={quote_plus(query)}"
            "&hl=en-IN&gl=IN&ceid=IN:en"
        )
        try:
            resp = await self._client.get(url)
            resp.raise_for_status()
            return parse_rss_titles(resp.text, limit=limit)
        except Exception:
            return []

    async def fetch(
        self,
        now_ist: datetime | None = None,
        symbols: list[str] | None = None,
    ) -> LiveMarketContext:
        ts = now_ist or datetime.now(tz=IST)
        if (
            self._cached_context is not None
            and self._cached_at is not None
            and (ts - self._cached_at) < self.cache_ttl
            and not symbols
        ):
            return self._cached_context

        macro_tasks = [
            self._fetch_yahoo_quote(label, ticker) for label, ticker in MACRO_TICKERS.items()
        ]
        market_news_task = self._fetch_rss(
            "NSE OR Nifty OR BankNifty OR RBI stock market India when:1d", limit=8
        )

        # Limit per-symbol RSS lookups to top 3 non-index candidates for speed
        stock_syms = [
            s for s in (symbols or []) if s not in {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}
        ][:3]
        sym_tasks = [
            self._fetch_rss(f"{sym} NSE stock India when:2d", limit=3) for sym in stock_syms
        ]

        results: list[Any] = await asyncio.gather(
            *macro_tasks,
            market_news_task,
            *sym_tasks,
            return_exceptions=True,
        )

        macro_quotes: list[MacroQuote] = []
        for item in results[: len(macro_tasks)]:
            if isinstance(item, MacroQuote):
                macro_quotes.append(item)

        mkt_res = results[len(macro_tasks)]
        market_headlines = mkt_res if isinstance(mkt_res, list) else []

        symbol_headlines: dict[str, list[str]] = {}
        for sym, res in zip(stock_syms, results[len(macro_tasks) + 1 :], strict=False):
            if isinstance(res, list) and res:
                symbol_headlines[sym] = res

        fii_dii: dict[str, Any] = {}
        fii_path = Path("data/fii_dii.json")
        if fii_path.exists():
            try:
                raw_fii = json.loads(fii_path.read_text(encoding="utf-8"))
                if isinstance(raw_fii, dict):
                    fii_dii = raw_fii
            except Exception:
                fii_dii = {}

        ctx = LiveMarketContext(
            fetched_at=ts,
            macro_quotes=macro_quotes,
            market_headlines=market_headlines,
            symbol_headlines=symbol_headlines,
            fii_dii_summary=fii_dii,
        )
        self._cached_at = ts
        self._cached_context = ctx
        return ctx
