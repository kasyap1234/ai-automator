"""SENSEX (BSE) for the shadow books: provider contract map, shadow-only symbols, recording."""

from __future__ import annotations

import gzip
import json
from datetime import date, datetime
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from test_live_rules_cycle_e2e import NOW
from test_shadow_books import _orch, _rows

from ai_automator.config import ShadowBookConfig, UpstoxConfig
from ai_automator.data.provider import IST
from ai_automator.data.upstox_provider import UpstoxDataProvider
from ai_automator.runtime.live_runner import LiveSessionRecorderLoop

EXP = "2026-12-10"
CONTRACTS = [
    {
        "trading_symbol": f"SENSEX {k} {t} 10 DEC 26",
        "instrument_key": f"BSE_FO|{k}{t}",
        "expiry": EXP,
        "lot_size": 25,
        "strike_price": float(k),
        "instrument_type": t,
    }
    for k in (82400, 82500)
    for t in ("CE", "PE")
]


def _provider(tmp_path: Path, calls: list[str]) -> UpstoxDataProvider:
    master = [
        {
            "segment": "NSE_FO",
            "instrument_type": "CE",
            "instrument_key": "NSE_FO|1",
            "trading_symbol": "NIFTY 25000 CE 08 DEC 26",
            "underlying_symbol": "NIFTY",
            "expiry": "2026-12-08",
            "lot_size": 65,
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append(path)
        if path.endswith(".json.gz"):
            return httpx.Response(200, content=gzip.compress(json.dumps(master).encode()))
        if path == "/v2/option/contract":
            assert request.url.params["instrument_key"] == "BSE_INDEX|SENSEX"
            return httpx.Response(200, json={"status": "success", "data": CONTRACTS})
        if path == "/v2/option/chain":
            side = {
                "market_data": {"ltp": 170, "bid_price": 168, "ask_price": 172, "oi": 400_000},
                "option_greeks": {"iv": 15.3, "delta": -0.19},
            }
            return httpx.Response(
                200,
                json={
                    "status": "success",
                    "data": [
                        {
                            "strike_price": 82500.0,
                            "underlying_spot_price": 83796.9,
                            "call_options": {**side, "instrument_key": "BSE_FO|82500CE"},
                            "put_options": {**side, "instrument_key": "BSE_FO|82500PE"},
                        }
                    ],
                },
            )
        if path == "/v2/market-quote/quotes":
            keys = request.url.params["instrument_key"].split(",")
            data = {
                k: {
                    "instrument_token": k,
                    "last_price": 99.0,
                    "depth": {"buy": [{"price": 98.0}], "sell": [{"price": 100.0}]},
                }
                for k in keys
            }
            return httpx.Response(200, json={"status": "success", "data": data})
        return httpx.Response(404)

    cfg = UpstoxConfig(instruments_cache_path=str(tmp_path / "instr.json.gz"))
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return UpstoxDataProvider(cfg, access_token="t", client=client)


@pytest.mark.asyncio
async def test_sensex_contracts_come_from_the_option_contract_api(tmp_path: Path) -> None:
    calls: list[str] = []
    prov = _provider(tmp_path, calls)
    as_of = datetime(2026, 12, 7, 15, 15, tzinfo=IST)
    assert await prov.get_available_expiries("SENSEX", as_of=as_of) == [date(2026, 12, 10)]
    await prov.get_available_expiries("SENSEX", as_of=as_of)
    assert calls.count("/v2/option/contract") == 1  # cached for the instrument day
    snap = await prov.get_option_chain("SENSEX", date(2026, 12, 10), as_of=as_of)
    put = next(c for c in snap.contracts if c.option_type.value == "PE")
    assert put.symbol == "SENSEX 82500 PE 10 DEC 26"  # real trading symbol, not a placeholder
    assert put.lot_size == 25  # not the default of 1
    assert snap.spot_price == pytest.approx(83796.9)
    # SENSEX never enters the NSE scanner universe
    assert "SENSEX" not in {u.symbol for u in await prov.get_fno_universe()}
    await prov._client.aclose()


@pytest.mark.asyncio
async def test_sensex_leg_quotes_resolve_after_a_restart(tmp_path: Path) -> None:
    calls: list[str] = []
    prov = _provider(tmp_path, calls)  # fresh process: no chain fetched yet
    quotes = await prov.get_quotes(["SENSEX 82400 PE 10 DEC 26", "SENSEX 82500 PE 10 DEC 26"])
    assert set(quotes) == {"SENSEX 82400 PE 10 DEC 26", "SENSEX 82500 PE 10 DEC 26"}
    assert quotes["SENSEX 82400 PE 10 DEC 26"].bid == 98.0
    await prov._client.aclose()


SENSEX_BOOK = [{"name": "SC_SENSEX", "strategies": ["SWING_CREDIT"], "symbols": ["SENSEX"]}]


@pytest.mark.asyncio
async def test_shadow_only_symbol_is_fetched_and_scored_without_touching_live(
    tmp_path: Path,
) -> None:
    sent: list[str] = []
    orch = _orch(
        tmp_path, sent, SENSEX_BOOK + [{"name": "SC_COPY", "strategies": ["SWING_CREDIT"]}]
    )
    fetched: list[str] = []
    real_context = orch.rules_engine._context  # type: ignore[union-attr]

    async def spy(sym, now, benchmark=None):
        fetched.append(sym)
        return await real_context(sym, now, benchmark)

    orch.rules_engine._context = spy  # type: ignore[union-attr,method-assign]
    res = await orch.run_decision_cycle(now_ist=NOW, render_charts=False)

    assert [a.underlying for a in res.advisories] == ["NIFTY"] and len(sent) == 1  # live only
    assert fetched == ["NIFTY", "SENSEX"]  # live symbol, then the shadow-only one
    sensex_db = tmp_path / "shadow" / "SC_SENSEX.db"
    assert _rows(sensex_db, "SELECT underlying, status FROM tracked_advisories") == [
        ("SENSEX", "OPEN")
    ]
    assert _rows(sensex_db, "SELECT same_as_live FROM shadow_signals") == [(0,)]
    # a book without symbols still scores only the live symbols
    copy_db = tmp_path / "shadow" / "SC_COPY.db"
    assert _rows(copy_db, "SELECT underlying FROM tracked_advisories") == [("NIFTY",)]
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_recorder_includes_indices_outside_the_nse_universe(tmp_path: Path) -> None:
    from test_live_rules_cycle_e2e import FakeUpstox

    loop = LiveSessionRecorderLoop(
        provider=FakeUpstox(),
        session_dir=tmp_path / "rec",
        symbols=["NIFTY", "SENSEX"],
        include_breadth=False,
    )
    stats = await loop.record_once(now_ist=NOW)
    assert stats["universe"] == 2 and stats["option_chains"] >= 2
    universe = json.loads((tmp_path / "rec" / "universe.json").read_text())
    rows = universe if isinstance(universe, list) else universe.get("items", universe)
    assert "SENSEX" in json.dumps(rows)


def test_shadow_book_symbols_are_validated() -> None:
    assert ShadowBookConfig(name="X", strategies=["SWING_CREDIT"], symbols=["sensex"]).symbols == [
        "SENSEX"
    ]
    with pytest.raises(ValidationError):
        ShadowBookConfig(name="X", strategies=["SWING_CREDIT"], symbols=["RELIANCE"])
    with pytest.raises(ValidationError):
        ShadowBookConfig(name="X", strategies=["SWING_CREDIT"], symbols=[])
