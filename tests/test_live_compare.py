import json
import sqlite3
from datetime import date
from types import SimpleNamespace

from ai_automator.backtest.live_compare import load_live, match, summarize


def _bt(entry: date, exit_: date, sym: str, strat: str, reason: str, gross: float):
    return SimpleNamespace(
        entry_date=entry,
        trading_date=exit_,
        underlying=sym,
        strategy=strat,
        lots=2,
        entry_credit_or_debit=-25.0,
        exit_reason=reason,
        gross_pnl_inr=gross,
        legs=[
            ("SELL", "PE", 23500.0, "2026-12-29", 60.0),
            ("BUY", "PE", 23300.0, "2026-12-29", 35.0),
        ],
    )


def _live(d: str, sym: str, strat: str, reason: str, pnl: float | None, status: str = "CLOSED"):
    legs = [
        {
            "side": "SELL",
            "option_type": "PE",
            "strike": 23500,
            "bid": 61,
            "ask": 62,
            "lot_size": 65,
        },
        {"side": "BUY", "option_type": "PE", "strike": 23300, "bid": 34, "ask": 35, "lot_size": 65},
    ]
    return {
        "trading_date": d,
        "underlying": sym,
        "strategy": strat,
        "legs_json": json.dumps(legs),
        "approved_lots": 1,
        "status": status,
        "exit_reason": reason,
        "closed_at": "2026-12-04T10:00:00+05:30",
        "est_pnl_inr": pnl,
    }


def test_match_pairs_on_entry_date_index_strategy_and_reports_unmatched() -> None:
    live = [
        _live("2026-12-01", "NIFTY", "SWING_CREDIT", "PREMIUM_TARGET", 900.0),
        _live("2026-12-02", "BANKNIFTY", "PANIC_PUT", "", None, status="OPEN"),
    ]
    bt = [
        _bt(date(2026, 12, 1), date(2026, 12, 3), "NIFTY", "SWING_CREDIT", "TARGET", 2000.0),
        _bt(
            date(2026, 12, 2),
            date(2026, 12, 9),
            "FINNIFTY",
            "MONTHLY_PUT",
            "STOP_INTRADAY",
            -3000.0,
        ),
    ]
    rows = match(live, bt)
    by = {(r.underlying, r.match): r for r in rows}
    both = by[("NIFTY", "BOTH")]
    assert both.live_shorts == both.bt_shorts == "23500PE"
    assert both.live_credit == 26.0 and both.bt_credit == 25.0  # shorts at bid, longs at ask
    assert both.live_exit == "TARGET 2026-12-04" and both.bt_exit == "TARGET 2026-12-03"
    assert both.live_pnl_per_lot == 900 and both.bt_pnl_per_lot == 1000
    assert by[("BANKNIFTY", "LIVE_ONLY")].live_exit == "OPEN"
    assert by[("FINNIFTY", "BACKTEST_ONLY")].bt_exit == "STOP 2026-12-09"
    text = summarize(rows)
    assert "1 in both, 1 live only, 1 backtest only" in text
    assert "gap -100" in text


def test_load_live_keeps_only_take_trade_positional_in_range(tmp_path) -> None:
    db = tmp_path / "s.db"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE tracked_advisories (trading_date TEXT, created_at TEXT, "
        "verdict_label TEXT, strategy TEXT)"
    )
    con.executemany(
        "INSERT INTO tracked_advisories VALUES (?,?,?,?)",
        [
            ("2026-12-01", "a", "TAKE_TRADE", "SWING_CREDIT"),
            ("2026-12-01", "b", "TAKE_TRADE", "TREND_ORB"),  # intraday, not compared
            ("2026-12-01", "c", "NO_TRADE", "SWING_CREDIT"),
            ("2026-11-30", "d", "TAKE_TRADE", "SWING_CREDIT"),  # before the window
        ],
    )
    con.commit()
    con.close()
    got = load_live(db, date(2026, 12, 1), date(2026, 12, 31), {"SWING_CREDIT"})
    assert [r["created_at"] for r in got] == ["a"]
