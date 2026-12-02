"""Backtest fixes from the 2026-12-02 strategy review (docs/strategy-review-2026-12-02.md)."""

from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from test_daily_market import _synthetic

from ai_automator.backtest import engine as eng
from ai_automator.backtest.daily_market import DailyMarket, bad_print_mask, bs_price
from ai_automator.execution_models import OrderSide, PositionDirection, TradeLeg
from ai_automator.models import OptionType

# ---------------------------------------------------------------- bad-print filter


def _chain_day(prices: dict[float, float] | None = None) -> pd.DataFrame:
    d, exp, spot = date(2025, 1, 6), date(2025, 1, 9), 24000.0
    rows = []
    for k in range(23000, 25050, 50):
        for ot in ("CE", "PE"):
            px = max(0.05, round(bs_price(spot, k, 3 / 365, 0.15, ot == "CE"), 2))
            if prices and ot == "PE" and float(k) in prices:
                px = prices[float(k)]
            rows.append(
                dict(
                    expiry=exp,
                    strike=float(k),
                    option_type=ot,
                    open=px,
                    close=px,
                    volume=10,
                )
            )
    return pd.DataFrame(rows), d, spot


def test_bad_print_mask_flags_off_smile_prints_only():
    g, d, spot = _chain_day()
    assert not bad_print_mask(g, d, spot, spot).any()
    clean = float(g[(g.strike == 23800) & (g.option_type == "PE")]["close"].iloc[0])
    g, d, spot = _chain_day({23800.0: round(clean * 3, 2)})
    bad = bad_print_mask(g, d, spot, spot)
    flagged = g[bad]
    assert list(zip(flagged["strike"], flagged["option_type"], strict=True)) == [
        (23800.0, "PE")
    ]


def test_bad_print_mask_ignores_untraded_rows():
    g, d, spot = _chain_day({23800.0: 999.0})
    g.loc[(g.strike == 23800) & (g.option_type == "PE"), "volume"] = 0
    assert not bad_print_mask(g, d, spot, spot).any()


def test_daily_market_treats_bad_prints_as_untraded(tmp_path):
    path, days = _synthetic(tmp_path, 25)
    df = pd.read_parquet(path)
    day = days[-3]
    hit = (
        (df["date"] == day)
        & (df["inst"] == "IDO")
        & (df["option_type"] == "PE")
        & (df["strike"] == 24300.0)
    )
    df.loc[hit, ["open", "close"]] = df.loc[hit, "close"] * 5
    df.to_parquet(path, index=False)
    snap = pd.Timestamp(day.isoformat()).tz_localize("Asia/Kolkata").replace(hour=15, minute=15)

    raw = DailyMarket(path, filter_bad_prints=False).chain_at("NIFTY", snap)
    mkt = DailyMarket(path)
    clean = mkt.chain_at("NIFTY", snap)

    def row(c):
        return c[(c["strike"] == 24300.0) & (c["option_type"] == "PE")].iloc[0]

    assert row(raw)["bid"] > 0  # the junk print is tradable without the filter
    assert row(clean)["bid"] == 0  # filtered: untraded, never picked for entry
    assert row(clean)["ltp"] < row(raw)["ltp"] / 2  # marked off the smile instead
    assert mkt.n_bad_prints >= 1


# ---------------------------------------------------------------- open-print take-profit


def _credit_open(expiry: date):
    intent = SimpleNamespace(
        stop_on_close_only=False,
        direction=PositionDirection.BULLISH,
        structure="credit_spread",
        trail_atr=None,
        premium_target_pct=0.5,
        premium_stop_mult=2.0,
        holding="swing",
        underlying="NIFTY",
        exit_days_before_expiry=0,
        max_hold_days=10,
    )
    return SimpleNamespace(
        intent=intent,
        stop_low=23000.0,
        stop_high=None,
        target=None,
        net_entry=-10.0,  # sold for 10
        expiry=expiry,
        entry_day=date(2025, 1, 6),
    )


@pytest.fixture
def cheap_to_close(monkeypatch):
    # costs 3 to buy back a spread sold for 10: 70% of the credit captured
    monkeypatch.setattr(eng, "_mark_cost_to_close", lambda mkt, o, snap: -3.0)
    return SimpleNamespace(snapshot_at_or_before=lambda sym, now: now)


def _at(d: date, h: int, m: int) -> pd.Timestamp:
    return pd.Timestamp(d.isoformat()).tz_localize("Asia/Kolkata").replace(hour=h, minute=m)


def test_open_premium_target_suppressed_by_default(cheap_to_close):
    o = _credit_open(date(2025, 1, 9))
    args = (24000.0, None, eng.time(15, 10), eng.time(15, 15))
    open_t, close_t = _at(date(2025, 1, 7), 9, 15), _at(date(2025, 1, 7), 15, 15)
    er = eng._exit_reason
    assert er(cheap_to_close, o, args[0], open_t, *args[2:], None, False) == ""
    assert er(cheap_to_close, o, args[0], open_t, *args[2:], None, True) == "TARGET"
    assert er(cheap_to_close, o, args[0], close_t, *args[2:], None, False) == "TARGET"


def test_open_suppression_keeps_expiry_flatten_and_stops(cheap_to_close):
    o = _credit_open(date(2025, 1, 9))
    expiry_open = _at(date(2025, 1, 9), 9, 15)
    sw = (eng.time(15, 10), eng.time(15, 15))
    assert eng._exit_reason(cheap_to_close, o, 24000.0, expiry_open, *sw, None, False) == (
        "TIME_EXPIRY"
    )
    gap_down = _at(date(2025, 1, 7), 9, 15)
    assert eng._exit_reason(cheap_to_close, o, 22900.0, gap_down, *sw, None, False) == "STOP"


def test_engine_config_defaults_to_close_only_premium_targets():
    from ai_automator.config import load_config

    cfg = load_config("config/settings.example.yaml")
    assert eng.EngineConfig(name="t", risk=cfg.risk).open_premium_targets is False


# ---------------------------------------------------------------- spread quote sanity


def _leg(k: float, side: OrderSide, px: float, ot: OptionType = OptionType.PE) -> TradeLeg:
    return TradeLeg(
        symbol=f"NIFTY {k:.0f} {ot.value}",
        underlying="NIFTY",
        expiry=date(2025, 1, 9),
        strike=k,
        option_type=ot,
        side=side,
        lot_size=75,
        reference_price=px,
        bid=px,
        ask=px,
    )


def test_quotes_sane_rejects_impossible_verticals():
    ok_credit = [_leg(23800, OrderSide.BUY, 20), _leg(24000, OrderSide.SELL, 60)]
    assert eng._quotes_sane(ok_credit, credit=True)
    # credit 192 on a 200-wide put spread: a bad print, not a trade
    junk_credit = [_leg(23800, OrderSide.BUY, 7), _leg(24000, OrderSide.SELL, 199)]
    assert not eng._quotes_sane(junk_credit, credit=True)
    # a "credit" spread that pays a debit
    assert not eng._quotes_sane(
        [_leg(23800, OrderSide.BUY, 60), _leg(24000, OrderSide.SELL, 50)], credit=True
    )
    # debit 0.60 on a 100-wide spread with both legs near 130
    junk_debit = [_leg(14000, OrderSide.BUY, 130.6), _leg(13900, OrderSide.SELL, 130.0)]
    assert not eng._quotes_sane(junk_debit, credit=False)
    ok_debit = [_leg(14000, OrderSide.BUY, 130), _leg(13900, OrderSide.SELL, 90)]
    assert eng._quotes_sane(ok_debit, credit=False)


def test_quotes_sane_condor_uses_widest_wing():
    condor = [
        _leg(23800, OrderSide.BUY, 10),
        _leg(24000, OrderSide.SELL, 40),
        _leg(24400, OrderSide.BUY, 10, OptionType.CE),
        _leg(24200, OrderSide.SELL, 40, OptionType.CE),
    ]
    assert eng._quotes_sane(condor, credit=True)


# ---------------------------------------------------------------- symbol order


def test_backtest_decides_symbols_in_config_order(tmp_path):
    from ai_automator.config import load_config
    from ai_automator.strategies.playbook import PlaybookParams

    path, _ = _synthetic(tmp_path, 25)
    df = pd.read_parquet(path)
    df = pd.concat([df, df.assign(symbol="BANKNIFTY")], ignore_index=True)
    df.to_parquet(path, index=False)
    mkt = DailyMarket(path)
    assert mkt.symbols == ["BANKNIFTY", "NIFTY"]
    seen: list[str] = []
    orig = mkt.context

    def spy(sym, now):
        seen.append(sym)
        return orig(sym, now)

    mkt.context = spy
    cfg = load_config("config/settings.example.yaml")
    cfg = cfg.model_copy(
        update={"runtime": cfg.runtime.model_copy(update={"rules_symbols": ["NIFTY", "BANKNIFTY"]})}
    )
    ec = eng.EngineConfig(name="t", risk=cfg.risk, params=PlaybookParams(enabled=("SWING_CREDIT",)))
    eng.run_playbook_backtest(mkt, cfg, ec, days=mkt.trading_days[-3:])
    assert seen[:2] == ["NIFTY", "BANKNIFTY"]
