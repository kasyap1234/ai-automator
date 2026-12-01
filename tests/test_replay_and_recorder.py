"""Tests for SessionRecorder Parquet round-trip, CSV import, and strict zero-lookahead replay."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from ai_automator.data.provider import IST
from ai_automator.data.recorder import SessionRecorder
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.models import (
    MarketBreadth,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    Timeframe,
    UnderlyingUniverseItem,
)


@pytest.mark.asyncio
async def test_recorder_and_zero_lookahead_replay(tmp_path: Path) -> None:
    session_dir = tmp_path / "rec_2026_11_26"
    rec = SessionRecorder(session_dir)
    rec.record_universe(
        [UnderlyingUniverseItem(symbol="NIFTY", is_index=True, has_weekly_expiry=True)]
    )

    t1 = datetime(2026, 11, 26, 10, 0, tzinfo=IST)
    t2 = datetime(2026, 11, 26, 10, 15, tzinfo=IST)
    t3 = datetime(2026, 11, 26, 10, 30, tzinfo=IST)

    df = pd.DataFrame(
        [
            {"timestamp": t1, "open": 24000, "high": 24020, "low": 23990, "close": 24010, "volume": 1000},  # noqa: E501
            {"timestamp": t2, "open": 24010, "high": 24040, "low": 24005, "close": 24035, "volume": 1200},  # noqa: E501
            {"timestamp": t3, "open": 24035, "high": 24090, "low": 24030, "close": 24080, "volume": 1500},  # noqa: E501
        ]
    ).set_index("timestamp")
    rec.record_candles("NIFTY", Timeframe.M15, df)

    exp = date(2026, 12, 3)
    for ts, spot in ((t2, 24035.0), (t3, 24080.0)):
        rec.record_option_chain(
            OptionChainSnapshot(
                underlying="NIFTY",
                spot_price=spot,
                timestamp=ts,
                expiry=exp,
                contracts=[
                    OptionContract(
                        symbol="NIFTY_24000_CE",
                        underlying="NIFTY",
                        expiry=exp,
                        strike=24000.0,
                        option_type=OptionType.CE,
                        ltp=120.0 if spot == 24035.0 else 155.0,
                        bid=119.5,
                        ask=120.5,
                        oi=100_000,
                        volume=10_000,
                    )
                ],
            )
        )
    rec.record_breadth(MarketBreadth(timestamp=t2, advances=120, declines=60, india_vix=13.2))
    rec.flush()

    clock = ReplayClock(t2)
    provider = ParquetReplayProvider(session_dir, clock=clock)

    # At t2 (10:15) only the 10:00 bar has CLOSED; the 10:15 bar (still forming) and the
    # 10:30 bar MUST NOT be visible
    candles_t2 = await provider.get_candles("NIFTY", Timeframe.M15)
    assert len(candles_t2) == 1
    assert candles_t2.index.max().to_pydatetime() == t1

    chain_t2 = await provider.get_option_chain("NIFTY", exp)
    assert chain_t2 is not None
    assert chain_t2.spot_price == 24035.0
    quotes_t2 = await provider.get_quotes(["NIFTY_24000_CE", "UNKNOWN"])
    assert set(quotes_t2) == {"NIFTY_24000_CE"}
    assert quotes_t2["NIFTY_24000_CE"].ltp == 120

    # Advance clock to t3 -> now t3 becomes visible
    clock.advance_to(t3)
    candles_t3 = await provider.get_candles("NIFTY", Timeframe.M15)
    assert len(candles_t3) == 2
    assert candles_t3.index.max().to_pydatetime() == t2
    chain_t3 = await provider.get_option_chain("NIFTY", exp)
    assert chain_t3 is not None
    assert chain_t3.spot_price == 24080.0
    assert (await provider.get_quotes(["NIFTY_24000_CE"]))["NIFTY_24000_CE"].ltp == 155

    # Today's daily bar only becomes visible after the 15:30 session close
    clock.advance_to(datetime(2026, 11, 26, 15, 45, tzinfo=IST))
    assert len(await provider.get_candles("NIFTY", Timeframe.M15)) == 3


@pytest.mark.asyncio
async def test_csv_importer_roundtrip(tmp_path: Path) -> None:
    csv_path = tmp_path / "reliance_5m.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close,volume\n"
        "2026-11-26T09:15:00+05:30,2900,2910,2895,2905,50000\n"
        "2026-11-26T09:20:00+05:30,2905,2915,2902,2912,55000\n",
        encoding="utf-8",
    )
    session_dir = tmp_path / "imported"
    rec = SessionRecorder(session_dir)
    count = rec.import_candles_csv(csv_path, symbol="RELIANCE", timeframe="5m")
    assert count == 2

    provider = ParquetReplayProvider(session_dir)
    df = await provider.get_candles("RELIANCE", "5m")
    assert len(df) == 2
    assert float(df["close"].iloc[-1]) == 2912.0
