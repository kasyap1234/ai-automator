"""Shadow books added 2026-12-05: FS_SENSEX, SC_FINNIFTY (own spread cap), EXPIRY_STRADDLE."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest
from test_live_rules_cycle_e2e import NOW
from test_rules_playbook import _ctx
from test_shadow_books import _orch, _rows

from ai_automator.backtest.zero_dte_check import load_recorded_day, score_recorded_straddle
from ai_automator.config import ShadowBookConfig, load_config
from ai_automator.data.provider import IST
from ai_automator.runtime.shadow import shadow_report
from ai_automator.strategies.playbook import PlaybookParams, _far_strangle


def test_far_strangle_runs_on_sensex_only_when_the_book_lists_it():
    ctx = _ctx(
        symbol="SENSEX",
        spot=83_000.0,
        now=datetime(2026, 12, 8, 15, 16, tzinfo=IST),  # Tuesday: Wed + Thu left
        expiry=date(2026, 12, 10),
        dte=2,
        minutes_since_open=361,
        atm_iv=14.0,
    )
    assert _far_strangle(ctx, PlaybookParams()) is None  # live: NIFTY only
    it = _far_strangle(ctx, PlaybookParams(fs_symbols=["SENSEX"]))  # as YAML loads it
    assert it is not None and it.underlying == "SENSEX" and it.lots_cap == 1
    assert it.short_put < 83_000 < it.short_call


def test_the_new_books_load_from_settings():
    books = {b.name: b for b in load_config("config/settings.yaml").runtime.shadow_books}
    assert books["FS_SENSEX"].symbols == ["SENSEX"]
    assert books["FS_SENSEX"].params == {"fs_symbols": ["SENSEX"]}
    assert books["SC_FINNIFTY"].symbols == ["FINNIFTY"]
    assert books["SC_FINNIFTY"].max_spread_pct == 2.5
    with pytest.raises(ValueError):
        ShadowBookConfig(name="X", strategies=["SWING_CREDIT"], max_spread_pct=0.0)


@pytest.mark.asyncio
async def test_a_book_can_use_its_own_leg_spread_cap(tmp_path: Path) -> None:
    sent: list[str] = []
    books = [
        {"name": "SC_COPY", "strategies": ["SWING_CREDIT"]},
        {"name": "SC_TIGHT", "strategies": ["SWING_CREDIT"], "max_spread_pct": 0.01},
    ]
    orch = _orch(tmp_path, sent, books)
    res = await orch.run_decision_cycle(now_ist=NOW, render_charts=False)
    assert [a.strategy for a in res.advisories] == ["SWING_CREDIT"] and len(sent) == 1
    copy_db = tmp_path / "shadow" / "SC_COPY.db"
    tight_db = tmp_path / "shadow" / "SC_TIGHT.db"
    assert _rows(copy_db, "SELECT status FROM shadow_signals") == [("OPENED",)]
    ((status, reason),) = _rows(tight_db, "SELECT status, reason FROM shadow_signals")
    assert status == "BLOCKED" and "liquidity" in reason
    # the live engine's own checks are untouched
    assert orch.rules_engine.liquidity.max_bid_ask_spread_pct == 1.5  # type: ignore[union-attr]
    await orch.notifier.close()


DAY = "2026-12-08"  # a NIFTY expiry Tuesday


def _recording(ce_ask_noon: float, expiry: str = DAY) -> pd.DataFrame:
    rows = []
    quotes = {  # strike: (CE bid, PE bid) at 09:20; spot ~26,000
        25_900: (130.0, 28.0),
        25_950: (95.0, 44.0),
        26_000: (66.0, 64.0),
        26_050: (43.0, 92.0),
        26_100: (27.0, 126.0),
    }
    for hhmm in ("09:15:50", "09:20:40", "12:00:10", "15:14:50", "15:20:00"):
        ts = pd.Timestamp(f"{DAY} {hhmm}", tz="Asia/Kolkata")
        for k, (cb, pb) in quotes.items():
            for ot, bid in (("CE", cb), ("PE", pb)):
                if k == 26_000 and hhmm == "12:00:10":
                    bid = ce_ask_noon - 1 if ot == "CE" else 40.0
                elif k == 26_000 and hhmm >= "15:14":
                    bid = 20.0 if ot == "CE" else 5.0
                rows.append(
                    dict(
                        underlying="NIFTY",
                        timestamp=ts,
                        expiry=pd.Timestamp(expiry),
                        strike=float(k),
                        option_type=ot,
                        bid=bid,
                        ask=bid + 1.0,
                        ltp=bid + 0.5,
                        spot_price=26_000.0,
                        lot_size=65,
                    )
                )
    return pd.DataFrame(rows)


def test_expiry_straddle_sells_at_0920_bids_with_a_stop_per_leg():
    calm = score_recorded_straddle(_recording(ce_ask_noon=80.0))
    assert calm["strike"] == 26_000 and calm["entry_time"] == "09:20:40"
    assert calm["credit"] == 130.0 and calm["stops"] == 0
    assert calm["pts"] == pytest.approx(130.0 - 21.0 - 6.0)  # bought back at the 15:14 asks
    assert calm["pnl_inr"] == pytest.approx(calm["pts"] * 65)
    # the call's ask reaches 1.3 x its 66 sale (85.8) at noon: stopped at that level + 2% slip,
    # not at the snapshot's later, higher ask
    spike = score_recorded_straddle(_recording(ce_ask_noon=90.0))
    assert spike["stops"] == 1
    assert spike["pts"] == pytest.approx((66.0 - 66.0 * 1.3 * 1.02) + (64.0 - 6.0), abs=0.01)
    # not an expiry day for NIFTY
    assert score_recorded_straddle(_recording(80.0, expiry="2026-12-15")) is None


def test_shadow_report_scores_the_expiry_straddle_from_recordings(tmp_path: Path):
    day_dir = tmp_path / "live" / DAY
    day_dir.mkdir(parents=True)
    _recording(ce_ask_noon=80.0).to_parquet(day_dir / "option_chains.parquet")
    assert load_recorded_day(day_dir) is not None
    report = shadow_report(tmp_path / "shadow", tmp_path / "live")
    line = next(r for r in report.splitlines() if r.startswith("EXPIRY_STRADDLE"))
    assert line.split()[1:3] == ["1", "100"]  # one day, a win
    assert "No shadow books" in shadow_report(tmp_path / "shadow")  # without recordings
