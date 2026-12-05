"""0DTE straddle backtest from bhavcopy OHLC, and the expiry-day open-print check."""

from datetime import time

import pandas as pd
import pytest

from ai_automator.backtest import ohlc_straddle as ox
from ai_automator.backtest.zero_dte_check import CHECKED, check_day

DAY = pd.Timestamp("2026-12-01")


def test_a_short_leg_is_stopped_on_its_day_high_else_closed_at_the_close():
    f = ox.Fills(half_spread=0.0, slip=0.02)
    e, x, hit = ox.short_leg_intraday(100.0, high=151.0, close=10.0, sl=0.5, fills=f)
    assert hit and e == 100.0 and x == pytest.approx(150.0 * 1.02)
    e, x, hit = ox.short_leg_intraday(100.0, high=149.0, close=10.0, sl=0.5, fills=f)
    assert not hit and x == 10.0
    # the open-print haircut lowers the sale price only
    e, _, _ = ox.short_leg_intraday(100.0, 120.0, 10.0, 0.5, ox.Fills(0.0, 0.02, 0.05))
    assert e == pytest.approx(95.0)


def test_atm_comes_from_parity_and_the_strangle_sits_half_a_straddle_out():
    strikes = [25800, 25850, 25900, 25950, 26000, 26050, 26100]
    ce = pd.Series([160, 125, 95, 70, 48, 30, 18], index=[float(k) for k in strikes])
    pe = pd.Series([20, 32, 50, 75, 105, 140, 180], index=[float(k) for k in strikes])
    spot, straddle, legs = ox.pick_strikes(ce, pe, strangle_em=0.0, wing_em=0.0)
    assert {k for _, k, _ in legs} == {25950.0}
    assert spot == pytest.approx(25945.0) and straddle == pytest.approx(145.0)
    _, _, legs = ox.pick_strikes(ce, pe, strangle_em=0.5, wing_em=0.0)
    assert legs == [("CE", 26050.0, -1), ("PE", 25850.0, -1)]  # 25945 +/- 72.5, outward


def _bhav(high_ce: float) -> pd.DataFrame:
    rows = []
    for k, (co, po) in {
        25850: (125, 32),
        25900: (95, 50),
        25950: (70, 75),
        26000: (48, 105),
        26050: (30, 140),
    }.items():
        for ot, o in (("CE", co), ("PE", po)):
            hi = high_ce if (ot == "CE" and k == 26050) else o * 1.2
            rows.append(
                dict(
                    date=DAY,
                    symbol="NIFTY",
                    inst="IDO",
                    expiry=DAY,
                    strike=float(k),
                    option_type=ot,
                    open=float(o),
                    high=hi,
                    low=1.0,
                    close=2.0,
                    volume=1000,
                    lot_size=65,
                )
            )
    return pd.DataFrame(rows)


def _recorded(ce_ask_later: float) -> pd.DataFrame:
    rows = []
    for hhmm, last in (("09:15:53", False), ("12:00:00", True), ("15:20:00", True)):
        ts = pd.Timestamp(f"2026-12-01 {hhmm}", tz="Asia/Kolkata")
        for k, (cb, pb) in {
            25850: (122, 31),
            25900: (93, 49),
            25950: (68, 73),
            26000: (47, 102),
            26050: (29, 137),
        }.items():
            for ot, bid in (("CE", cb), ("PE", pb)):
                if last:
                    bid = ce_ask_later - 1 if (ot == "CE" and k == 26050 and hhmm < "15") else 1.0
                rows.append(
                    dict(
                        underlying="NIFTY",
                        timestamp=ts,
                        expiry=DAY,
                        strike=float(k),
                        option_type=ot,
                        bid=float(bid),
                        ask=float(bid) + 1,
                        ltp=float(bid),
                        spot_price=25950.0,
                    )
                )
    return pd.DataFrame(rows)


def test_expiry_day_check_measures_the_gap_between_open_print_and_recorded_bid():
    v = CHECKED[0]  # strangle 0.5EM SL50: 26050 CE + 25850 PE
    row = check_day(
        _recorded(ce_ask_later=20.0), _bhav(high_ce=36.0), "NIFTY", v, time(9, 15), time(15, 20)
    )
    assert row["strikes"] == "26050CE 25850PE"
    assert row["open_prem"] == 62.0 and row["rec_bid_prem"] == 60.0  # 30+32 vs 29+31
    assert row["entry_gap_pct"] == pytest.approx(100 * 2 / 62, abs=0.01)
    assert row["bt_stops"] == 0 and row["rec_stops"] == 0
    assert row["rec_pts"] == pytest.approx(60.0 - 2 * 2.0)  # bought back at the 15:20 asks


def test_expiry_day_check_counts_stops_on_both_sides():
    v = CHECKED[0]
    # the call trades through 1.5x its open/bid in both the day high and a recorded ask
    row = check_day(
        _recorded(ce_ask_later=50.0), _bhav(high_ce=60.0), "NIFTY", v, time(9, 15), time(15, 20)
    )
    assert row["bt_stops"] == 1 and row["rec_stops"] == 1
    assert row["rec_pts"] == pytest.approx((29 - 50) + (31 - 2))


def test_a_day_before_the_nearest_expiry_is_not_compared():
    b = _bhav(high_ce=36.0).assign(expiry=DAY + pd.Timedelta(days=7))
    rec = _recorded(ce_ask_later=20.0).assign(expiry=DAY + pd.Timedelta(days=7))
    assert check_day(rec, b, "NIFTY", CHECKED[0], time(9, 15), time(15, 20)) is None
