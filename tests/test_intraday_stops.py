from datetime import date
from types import SimpleNamespace

from ai_automator.backtest.daily_market import bs_price
from ai_automator.backtest.intraday_stops import intraday_stop_prices
from ai_automator.execution_models import OptionType, OrderSide, PositionLeg

DAY = date(2026, 3, 10)
EXP = date(2026, 3, 20)
T = (10 + 0.01) / 365.0


def _px(spot: float, k: float, vol: float = 0.15) -> float:
    return bs_price(spot, k, T, vol, call=False)


def _bull_put(close_spot: float) -> tuple[SimpleNamespace, dict]:
    legs = [
        PositionLeg(
            symbol="S",
            underlying="NIFTY",
            expiry=EXP,
            strike=23500,
            option_type=OptionType.PE,
            side=OrderSide.SELL,
            lot_size=65,
            lots=1,
            avg_entry_price=60.0,
        ),
        PositionLeg(
            symbol="L",
            underlying="NIFTY",
            expiry=EXP,
            strike=23300,
            option_type=OptionType.PE,
            side=OrderSide.BUY,
            lot_size=65,
            lots=1,
            avg_entry_price=35.0,
        ),
    ]
    intent = SimpleNamespace(structure="credit_spread", premium_stop_mult=2.0)
    o = SimpleNamespace(
        intent=intent,
        pos=SimpleNamespace(legs=legs),
        net_entry=-25.0,
        stop_low=23500.0,
        stop_high=None,
    )
    prints = {
        "S": (320.0, 40.0, _px(close_spot, 23500), True),
        "L": (110.0, 20.0, _px(close_spot, 23300), True),
    }
    return o, prints


def test_no_exit_when_day_stays_clear_of_the_stops() -> None:
    o, prints = _bull_put(24300)
    assert intraday_stop_prices(o, DAY, "model", 24300, 24400, 24200, 24300, prints) is None


def test_model_exits_at_the_strike_breach_even_if_the_close_recovers() -> None:
    o, prints = _bull_put(24000)
    # low pierces the 23500 short strike, close is back at 24000: the daily check never sees it
    out = intraday_stop_prices(o, DAY, "model", 24000, 24050, 23450, 24000, prints)
    assert out is not None
    short_mid = out["S"][0]
    assert short_mid > prints["S"][2]  # valued at the breach, not at the recovered close
    assert abs(short_mid - out["L"][0]) <= 200.0


def test_worst_uses_real_prints_on_the_triggered_side_capped_at_width() -> None:
    o, prints = _bull_put(24000)
    out = intraday_stop_prices(o, DAY, "worst", 24000, 24050, 23450, 24000, prints)
    assert out is not None
    cost = out["S"][0] - out["L"][0]
    assert 0 < cost <= 200.0 + 1e-6  # never beyond the 200-point width
    assert out["S"][0] >= out["L"][0]


def test_anchored_uses_the_spike_iv_and_costs_more_than_model() -> None:
    o, prints = _bull_put(24000)
    o.intent.premium_stop_mult = None  # strike breach is the trigger; exit at 23500
    args = (24000, 24050, 23450, 24000, prints)
    model = intraday_stop_prices(o, DAY, "model", *args)
    anch = intraday_stop_prices(o, DAY, "anchored", *args)
    assert model is not None and anch is not None
    # short put printed 320 at the low: far richer than 15% vol implies
    assert anch["S"][0] - anch["L"][0] > model["S"][0] - model["L"][0]


def test_premium_stop_first_exits_at_the_stop_level_in_both_modes() -> None:
    o, prints = _bull_put(24000)
    args = (24000, 24050, 23450, 24000, prints)
    for mode in ("model", "anchored"):
        out = intraday_stop_prices(o, DAY, mode, *args)
        assert out is not None
        assert abs((out["S"][0] - out["L"][0]) - 75.0) < 0.01  # credit 25 + 2x25 loss
