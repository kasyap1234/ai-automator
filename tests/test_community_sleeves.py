"""Community sleeves (2026-12-05): two-expiry calendars, debit exits, relabelled contracts."""

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import ValidationError

from ai_automator.backtest import engine as eng
from ai_automator.backtest.daily_market import bs_price, contract_symbol
from ai_automator.execution_models import OrderSide, PositionDirection, TradeAction
from ai_automator.risk.collateral import compute_defined_risk_and_reward
from ai_automator.strategies.playbook import TradeIntent, _monthlies

TODAY = date(2025, 3, 3)
NEAR, FAR = date(2025, 3, 27), date(2025, 4, 24)
SPOT = 22000.0


def _chain(near_px: float | None = None) -> pd.DataFrame:
    rows = []
    for exp in (NEAR, FAR):
        t = (exp - TODAY).days / 365.0
        for k in range(21500, 22550, 50):
            for ot in ("CE", "PE"):
                px = round(bs_price(SPOT, k, t, 0.14, ot == "CE"), 2)
                if near_px is not None and exp == NEAR and k == 22000:
                    px = near_px
                rows.append(
                    dict(
                        contract_symbol=contract_symbol("NIFTY", exp, float(k), ot),
                        expiry=exp.isoformat(),
                        strike=float(k),
                        option_type=ot,
                        ltp=px,
                        bid=px - 0.5,
                        ask=px + 0.5,
                        oi=1e6,
                        lot_size=75,
                        spot_price=SPOT,
                        delta=float("nan"),
                    )
                )
    return pd.DataFrame(rows)


def _intent() -> TradeIntent:
    return TradeIntent(
        strategy="CALENDAR",
        underlying="NIFTY",
        direction=PositionDirection.NEUTRAL,
        structure="calendar",
        spot=SPOT,
        atr=200.0,
        short_call=22000.0,
        holding="swing",
        min_expiry_dte=(NEAR - TODAY).days,
        long_expiry_dte=(FAR - TODAY).days,
        debit_take_pct=0.25,
        debit_stop_pct=0.4,
    )


def _fill_time() -> pd.Timestamp:
    return pd.Timestamp(f"{TODAY.isoformat()} 15:20", tz="Asia/Kolkata")


def test_calendar_sells_the_near_expiry_and_buys_the_far_one_at_one_strike():
    plan = eng.build_plan_from_intent(_intent(), _chain(), _fill_time())
    assert plan is not None and plan.action == TradeAction.CALENDAR
    by_side = {leg.side: leg for leg in plan.legs}
    assert by_side[OrderSide.SELL].expiry == NEAR and by_side[OrderSide.BUY].expiry == FAR
    assert {leg.strike for leg in plan.legs} == {22000.0}
    # the gate sizes on the whole debit, and needs a reward for its R:R and charges checks
    risk, reward = compute_defined_risk_and_reward(plan)
    debit = by_side[OrderSide.BUY].ask - by_side[OrderSide.SELL].bid
    assert risk == pytest.approx(debit * 75)
    assert reward > 0.9 * risk  # passes min_risk_reward 0.9 for a normal ATM calendar


def test_calendar_with_the_near_leg_above_the_far_leg_is_a_bad_print():
    far_px = float(
        _chain()
        .query("expiry == @FAR.isoformat() and strike == 22000 and option_type == 'CE'")["ltp"]
        .iloc[0]
    )
    assert eng.build_plan_from_intent(_intent(), _chain(near_px=far_px + 5), _fill_time()) is None


def test_time_exits_follow_the_sold_expiry():
    plan = eng.build_plan_from_intent(_intent(), _chain(), _fill_time())
    o = SimpleNamespace(pos=SimpleNamespace(legs=plan.legs))
    assert eng._Open.expiry.fget(o) == NEAR


def test_a_relabelled_contract_is_found_under_its_new_expiry():
    # NSE moved BANKNIFTY 2025-09-25 contracts to 2025-09-30 on 2025-08-01
    snap = pd.Timestamp("2025-08-01 15:15", tz="Asia/Kolkata")
    old = contract_symbol("BANKNIFTY", date(2025, 9, 25), 56500.0, "PE")
    new = contract_symbol("BANKNIFTY", date(2025, 9, 30), 56500.0, "PE")
    mkt = SimpleNamespace(quote={(new, snap.value): (990.0, 1000.0, 995.0)})
    o = SimpleNamespace(last_q={}, pos=SimpleNamespace(legs=[], underlying="BANKNIFTY"))
    assert eng._leg_quote(mkt, o, old, snap) == (990.0, 1000.0, 995.0)
    # a weekly 7 days away is a different contract, not a relabel
    week = contract_symbol("BANKNIFTY", date(2025, 10, 2), 56500.0, "PE")
    mkt = SimpleNamespace(quote={(week, snap.value): (1.0, 2.0, 1.5)})
    assert eng._relabelled_quote(mkt, old, snap) is None


def _debit_open(value_to_close: float, monkeypatch) -> tuple:
    monkeypatch.setattr(eng, "_mark_cost_to_close", lambda mkt, o, snap: value_to_close)
    monkeypatch.setattr(eng, "_calendar_quotes_sane", lambda mkt, o, now: True)
    intent = SimpleNamespace(
        stop_on_close_only=False,
        direction=PositionDirection.NEUTRAL,
        structure="calendar",
        trail_atr=None,
        premium_target_pct=None,
        premium_stop_mult=None,
        debit_take_pct=0.25,
        debit_stop_pct=0.4,
        holding="swing",
        underlying="NIFTY",
        exit_days_before_expiry=7,
        max_hold_days=30,
    )
    o = SimpleNamespace(
        intent=intent,
        stop_low=None,
        stop_high=None,
        target=None,
        net_entry=100.0,
        expiry=NEAR,
        entry_day=TODAY,
    )
    mkt = SimpleNamespace(snapshot_at_or_before=lambda sym, now: now)
    return mkt, o


def _at(h: int, m: int) -> pd.Timestamp:
    return pd.Timestamp("2025-03-05 00:00", tz="Asia/Kolkata").replace(hour=h, minute=m)


SW = (eng.time(15, 10), eng.time(15, 15), None)


def test_debit_take_profit_and_stop(monkeypatch):
    mkt, o = _debit_open(126.0, monkeypatch)  # bought for 100, now worth 126: +26%
    assert eng._exit_reason(mkt, o, SPOT, _at(15, 15), *SW, False) == "TARGET"
    assert eng._exit_reason(mkt, o, SPOT, _at(9, 15), *SW, False) == ""  # no open-print target
    mkt, o = _debit_open(59.0, monkeypatch)  # -41%
    assert eng._exit_reason(mkt, o, SPOT, _at(15, 15), *SW, False) == "STOP"
    assert eng._exit_reason(mkt, o, SPOT, _at(9, 15), *SW, False, True) == "STOP"
    # open-print stops can be switched off (thin far-month opens)
    assert eng._exit_reason(mkt, o, SPOT, _at(9, 15), *SW, False, False) == ""
    mkt, o = _debit_open(90.0, monkeypatch)
    assert eng._exit_reason(mkt, o, SPOT, _at(15, 15), *SW, False) == ""


def test_monthly_expiries_are_the_last_of_each_month():
    ctx = SimpleNamespace(
        expiries=(
            date(2025, 3, 6),
            date(2025, 3, 13),
            date(2025, 3, 27),
            date(2025, 4, 3),
            date(2025, 4, 24),
            date(2025, 6, 26),
        )
    )
    assert _monthlies(ctx) == (date(2025, 3, 27), date(2025, 4, 24), date(2025, 6, 26))


def test_calendar_is_backtest_only():
    from ai_automator.config import RuntimeConfig, ShadowBookConfig

    with pytest.raises(ValidationError):
        ShadowBookConfig(name="CAL", strategies=["CALENDAR"])
    with pytest.raises(ValidationError):
        RuntimeConfig(rules_strategies=["SWING_CREDIT", "CALENDAR"])
    assert ShadowBookConfig(name="MG", strategies=["MANAGED_CONDOR"]).strategies == [
        "MANAGED_CONDOR"
    ]
