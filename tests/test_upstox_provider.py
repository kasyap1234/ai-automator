"""Offline unit tests for UpstoxDataProvider and LiveQuotePaperBroker."""

from __future__ import annotations

import gzip
import json
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest

from ai_automator.config import UpstoxConfig
from ai_automator.data.provider import IST
from ai_automator.data.upstox_provider import UpstoxDataProvider
from ai_automator.models import OptionType


def _sample_instruments_gz() -> bytes:
    exp_ms = int(datetime(2026, 12, 3, 15, 30, tzinfo=IST).timestamp() * 1000)
    monthly_ms = int(datetime(2026, 12, 31, 15, 30, tzinfo=IST).timestamp() * 1000)
    rows = [
        {
            "segment": "NSE_EQ",
            "instrument_type": "EQ",
            "instrument_key": "NSE_EQ|INE002A01018",
            "trading_symbol": "RELIANCE",
        },
        {
            "segment": "NSE_FO",
            "instrument_type": "CE",
            "instrument_key": "NSE_FO|10001",
            "trading_symbol": "NIFTY26D0324000CE",
            "underlying_symbol": "NIFTY",
            "expiry": exp_ms,
            "lot_size": 75,
        },
        {
            "segment": "NSE_FO",
            "instrument_type": "PE",
            "instrument_key": "NSE_FO|10002",
            "trading_symbol": "NIFTY26D0324000PE",
            "underlying_symbol": "NIFTY",
            "expiry": exp_ms,
            "lot_size": 75,
        },
        {
            "segment": "NSE_FO",
            "instrument_type": "FUT",
            "instrument_key": "NSE_FO|10009",
            "trading_symbol": "NIFTY26DECFUT",
            "underlying_symbol": "NIFTY",
            "expiry": monthly_ms,
            "lot_size": 75,
        },
        {
            "segment": "NSE_FO",
            "instrument_type": "CE",
            "instrument_key": "NSE_FO|20001",
            "trading_symbol": "RELIANCE26DEC3000CE",
            "underlying_symbol": "RELIANCE",
            "expiry": monthly_ms,
            "lot_size": 250,
        },
    ]
    return gzip.compress(json.dumps(rows).encode("utf-8"))


def _make_mock_provider(tmp_path: Path) -> tuple[UpstoxDataProvider, httpx.AsyncClient]:
    gz_bytes = _sample_instruments_gz()

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if str(request.url) == "https://mock.upstox/NSE.json.gz":
            return httpx.Response(200, content=gz_bytes)
        if "/v3/historical-candle/intraday/" in path:
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "candles": [
                            [
                                "2026-11-26T09:30:00+05:30",
                                24010.0,
                                24035.0,
                                24005.0,
                                24030.0,
                                8000,
                                0,
                            ],
                            [
                                "2026-11-26T09:45:00+05:30",
                                24030.0,
                                24060.0,
                                24020.0,
                                24055.0,
                                9500,
                                0,
                            ],
                        ]
                    },
                },
            )
        if "/v3/historical-candle/" in path:
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "candles": [
                            [
                                "2026-11-25T15:15:00+05:30",
                                23980.0,
                                24015.0,
                                23975.0,
                                24005.0,
                                6200,
                                0,
                            ],
                            [
                                "2026-11-26T09:15:00+05:30",
                                24005.0,
                                24020.0,
                                23990.0,
                                24010.0,
                                7100,
                                0,
                            ],
                        ]
                    },
                },
            )
        if path == "/v2/option/chain":
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "expiry": "2026-12-03",
                            "strike_price": 24000.0,
                            "underlying_spot_price": 24032.5,
                            "call_options": {
                                "instrument_key": "NSE_FO|10001",
                                "market_data": {
                                    "ltp": 145.0,
                                    "bid_price": 144.5,
                                    "ask_price": 145.5,
                                    "oi": 320000,
                                    "prev_oi": 290000,
                                    "volume": 55000,
                                },
                                "option_greeks": {
                                    "iv": 13.8,
                                    "delta": 0.52,
                                    "gamma": 0.001,
                                    "theta": -12.4,
                                    "vega": 9.1,
                                },
                            },
                            "put_options": {
                                "instrument_key": "NSE_FO|10002",
                                "market_data": {
                                    "ltp": 118.0,
                                    "bid_price": 117.5,
                                    "ask_price": 118.5,
                                    "oi": 410000,
                                    "prev_oi": 360000,
                                    "volume": 61000,
                                },
                                "option_greeks": {
                                    "iv": 14.2,
                                    "delta": -0.48,
                                    "gamma": 0.001,
                                    "theta": -11.9,
                                    "vega": 9.0,
                                },
                            },
                        }
                    ],
                },
            )
        if path == "/v2/market-quote/quotes":
            ikey = request.url.params.get("instrument_key", "")
            if ikey == "NSE_INDEX|India VIX":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {"NSE_INDEX:India VIX": {"last_price": 13.45}},
                    },
                )
            if ikey == "NSE_FO|10009":
                return httpx.Response(
                    200,
                    json={
                        "status": "success",
                        "data": {"NSE_FO:NIFTY26DECFUT": {"last_price": 24085.0, "oi": 1250000}},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": {
                        "NSE_FO:NIFTY26D0324000CE": {
                            "last_price": 146.0,
                            "depth": {
                                "buy": [{"price": 145.6}],
                                "sell": [{"price": 146.2}],
                            },
                        }
                    },
                },
            )
        return httpx.Response(404, json={"status": "error", "message": f"Unexpected {path}"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    cfg = UpstoxConfig(
        base_url="https://api.upstox.com",
        instruments_url="https://mock.upstox/NSE.json.gz",
        instruments_cache_path=str(tmp_path / "nse_cache.json.gz"),
    )
    provider = UpstoxDataProvider(cfg, access_token="test-token", client=client)
    return provider, client


@pytest.mark.asyncio
async def test_upstox_universe_candles_option_chain_breadth_and_ping(tmp_path: Path) -> None:
    provider, client = _make_mock_provider(tmp_path)
    try:
        universe = await provider.get_fno_universe()
        assert [u.symbol for u in universe] == ["NIFTY", "RELIANCE"]
        assert universe[0].is_index is True
        assert universe[0].has_weekly_expiry is True
        assert universe[0].lot_size == 75
        assert universe[1].lot_size == 250

        as_of = datetime(2026, 11, 26, 9, 30, tzinfo=IST)
        candles = await provider.get_candles("NIFTY", "15m", limit=10, as_of=as_of)
        # Merged historical + intraday, filtered strictly <= 09:30 IST
        assert len(candles) == 3
        assert float(candles["close"].iloc[-1]) == pytest.approx(24030.0)
        assert candles.index.tzinfo is not None

        expiries = await provider.get_available_expiries("NIFTY", as_of=as_of)
        assert expiries == [date(2026, 12, 3)]

        chain = await provider.get_option_chain("NIFTY", date(2026, 12, 3), as_of=as_of)
        assert chain is not None
        assert chain.spot_price == pytest.approx(24032.5)
        assert chain.futures_price == pytest.approx(24085.0)
        assert chain.futures_oi == 1250000
        assert len(chain.contracts) == 2

        ce = next(c for c in chain.contracts if c.option_type == OptionType.CE)
        assert ce.symbol == "NIFTY26D0324000CE"
        assert ce.oi_change == 30000
        assert ce.bid == pytest.approx(144.5)
        assert ce.ask == pytest.approx(145.5)
        assert ce.delta == pytest.approx(0.52)

        breadth = await provider.get_market_breadth(as_of=as_of)
        assert breadth is not None
        assert breadth.india_vix == pytest.approx(13.45)

        assert await provider.ping() is True
    finally:
        await client.aclose()
