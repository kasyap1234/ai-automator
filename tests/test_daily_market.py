from datetime import date, timedelta

import pandas as pd
import pytest

from ai_automator.backtest.daily_market import DailyMarket, bs_price, implied_vol


def test_implied_vol_round_trip():
    for call in (True, False):
        px = bs_price(24000, 24100, 5 / 365, 0.14, call)
        iv = implied_vol(px, 24000, 24100, 5 / 365, call)
        assert iv == pytest.approx(14.0, abs=0.01)
    assert implied_vol(0.0, 24000, 24100, 5 / 365, True) is None


def _synthetic(tmp_path, n_days=30, option_oi=100_000):
    rows = []
    d = date(2025, 1, 6)
    days = []
    while len(days) < n_days:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    expiries = [x for x in days if x.weekday() == 3] + [days[-1] + timedelta(days=7)]
    for i, day in enumerate(days):
        spot = 24000 + 20 * i
        exp = next(e for e in expiries if e >= day)
        rows.append(
            dict(
                date=day,
                inst="IDF",
                symbol="NIFTY",
                expiry=exp,
                strike=float("nan"),
                option_type="",
                open=spot + 40,
                high=spot + 140,
                low=spot - 60,
                close=spot + 50,
                underlying=spot,
                oi=1000,
                volume=5000,
                lot_size=75,
            )
        )
        t = max(1, (exp - day).days) / 365
        for k in range(23000, 25100, 50):
            for ot in ("CE", "PE"):
                px = max(0.05, round(bs_price(spot, k, t, 0.15, ot == "CE"), 2))
                rows.append(
                    dict(
                        date=day,
                        inst="IDO",
                        symbol="NIFTY",
                        expiry=exp,
                        strike=float(k),
                        option_type=ot,
                        open=px,
                        high=px,
                        low=px,
                        close=px,
                        underlying=spot,
                        oi=option_oi,
                        volume=10,
                        lot_size=75,
                    )
                )
    path = tmp_path / "fo.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path, days


def test_daily_market_snapshots_context_and_quotes(tmp_path):
    path, days = _synthetic(tmp_path)
    mkt = DailyMarket(path)
    assert mkt.trading_days == days
    day = days[-3]
    o, c = mkt.day_bar_closes("NIFTY", day)
    assert (o.hour, o.minute, c.hour, c.minute) == (9, 15, 15, 15)
    # entry fill stays on the triggering print, not the next one
    assert mkt.snapshot_at_or_after("NIFTY", c + pd.Timedelta(minutes=5)) == c
    assert mkt.snapshot_at_or_after("NIFTY", o + pd.Timedelta(minutes=5)) == o
    # no intraday decisions: context only at the close snapshot
    assert mkt.context("NIFTY", o) is None
    ctx = mkt.context("NIFTY", c)
    assert ctx is not None and ctx.atm_iv == pytest.approx(15.0, abs=0.5)
    assert ctx.d_trend == 1 and ctx.strike_step == 50
    # daily bars hide today; the 5m proxy shows open at 09:15 and close at 15:15
    assert mkt.closed("NIFTY", "1d", c).index[-1] < day
    assert float(mkt.closed("NIFTY", "5m", o)["close"].iloc[0]) < float(
        mkt.closed("NIFTY", "5m", c)["close"].iloc[0]
    )
    chain = mkt.chain_at("NIFTY", c)
    row = chain.iloc[0]
    bid, ask, ltp = mkt.quote[(row["contract_symbol"], c.value)]
    assert bid <= ltp <= ask and ask - bid >= 0.1 - 1e-9


def test_daily_market_runs_through_engine(tmp_path):
    from ai_automator.backtest.engine import EngineConfig, run_playbook_backtest
    from ai_automator.config import load_config
    from ai_automator.strategies.playbook import PlaybookParams

    path, _ = _synthetic(tmp_path, 40)
    mkt = DailyMarket(path)
    cfg = load_config("config/settings.example.yaml")
    ec = EngineConfig(
        name="t", risk=cfg.risk, params=PlaybookParams(enabled=("SWING_CREDIT", "SWING_TREND"))
    )
    r = run_playbook_backtest(mkt, cfg, ec)
    assert r.trades, "steady uptrend should produce positional trades"
    assert all(t.holding == "swing" for t in r.trades)
    assert {t.exit_reason for t in r.trades} <= {
        "STOP",
        "TARGET",
        "TIME_EXPIRY",
        "TIME_MAX_HOLD",
        "END_OF_TEST",
    }


def test_read_old_day_derives_spot_and_lot(tmp_path):
    import zipfile

    from ai_automator.data.nse_bhavcopy import read_old_day

    hdr = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
        "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,"
    )
    spot, lot, t = 8000.0, 75, 7 / 365
    rows = [hdr]
    # futures: turnover (lakh) = contracts * lot * price / 1e5
    rows.append(
        "FUTIDX,NIFTY,08-Jun-16,0,XX,8010,8030,7990,8010,8010,1000,"
        f"{1000 * lot * 8010 / 1e5},1,0,01-JUN-2016,"
    )
    for k in range(7800, 8250, 50):
        c = max(0.05, round(bs_price(spot, k, t, 0.15, True), 2))
        p = max(0.05, round(bs_price(spot, k, t, 0.15, False), 2))
        for ot, px in (("CE", c), ("PE", p)):
            rows.append(
                f"OPTIDX,NIFTY,08-Jun-16,{k},{ot},{px},{px},{px},{px},{px},10,1,100,0,01-JUN-2016,"
            )
    path = tmp_path / "fo_old.csv.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("fo.csv", "\n".join(rows) + "\n")
    df = read_old_day(path, {"NIFTY"}, 0.15, 3)
    assert set(df["inst"]) == {"IDF", "IDO"} and (df["lot_size"] == lot).all()
    assert df["underlying"].iloc[0] == pytest.approx(spot, rel=0.002)  # parity, 2-digit years
    assert str(df["expiry"].iloc[0]) == "2016-06-08"


def test_untraded_contracts_are_repriced_not_carried_stale():
    """Bhavcopy repeats an untraded contract's old close; the market reprices it off the
    traded strikes' IV at the current spot so a quiet spread wing is not marked stale."""
    import numpy as np

    from ai_automator.backtest.daily_market import model_untraded_prices

    spot, t = 24_000.0, 10 / 365
    strikes = np.arange(23_000.0, 25_050.0, 100.0)
    is_call = strikes >= spot
    px = np.array([bs_price(spot, k, t, 0.15, c) for k, c in zip(strikes, is_call, strict=True)])
    traded = np.ones(len(strikes), dtype=bool)
    traded[[0, 3, -1]] = False  # far wings and one inner strike did not trade
    stale = px.copy()
    stale[~traded] = 999.0  # a days-old close carried forward
    out = model_untraded_prices(
        spot, strikes, is_call, np.full(len(strikes), t), np.zeros(len(strikes)), stale, traded
    )
    assert np.isnan(out[traded]).all()
    assert out[~traded] == pytest.approx(px[~traded], rel=0.02, abs=0.05)


def test_open_snapshot_prices_untraded_wing_instead_of_dropping_it(tmp_path):
    path, days = _synthetic(tmp_path)
    df = pd.read_parquet(path)
    day = days[-3]
    wing = (df["date"] == day) & (df["inst"] == "IDO") & (df["strike"] == 23_000.0)
    df.loc[wing, ["open", "volume"]] = [0.0, 0]
    df.to_parquet(path, index=False)
    mkt = DailyMarket(path)
    o, _ = mkt.day_bar_closes("NIFTY", day)
    chain = mkt.chain_at("NIFTY", o)
    row = chain[(chain["strike"] == 23_000.0) & (chain["option_type"] == "PE")]
    assert len(row) == 1 and row["bid"].iloc[0] == 0.0  # quoted, but never picked for entry
    assert float(row["ltp"].iloc[0]) > 0
    legacy = DailyMarket(path, model_untraded=False).chain_at("NIFTY", o)
    assert legacy[legacy["strike"] == 23_000.0].empty


def _run(path, **kw):
    from ai_automator.backtest.engine import EngineConfig, run_playbook_backtest
    from ai_automator.config import load_config
    from ai_automator.strategies.playbook import PlaybookParams

    cfg = load_config("config/settings.example.yaml")
    ec = EngineConfig(
        name="t",
        risk=cfg.risk,
        params=PlaybookParams(enabled=("SWING_CREDIT", "SWING_TREND")),
        **kw,
    )
    return run_playbook_backtest(DailyMarket(path), cfg, ec)


def test_engine_marks_open_positions_daily(tmp_path):
    path, days = _synthetic(tmp_path, 40)
    r = _run(path)
    assert set(r.equity_mtm) == set(days)
    held_days = set()
    for t in r.trades:
        d = t.entry_date
        while d < t.trading_date:
            held_days.add(d)
            d += timedelta(days=1)
    # flat days: equity is exactly the realized P&L; held days carry an open mark
    for d in days:
        if d not in held_days and d != days[-1]:
            realized = sum(t.net_pnl_inr for t in r.trades if t.trading_date <= d)
            assert r.equity_mtm[d] == pytest.approx(realized, abs=0.01)
    realized_on = {
        d: sum(t.net_pnl_inr for t in r.trades if t.trading_date <= d) for d in held_days
    }
    assert any(abs(r.equity_mtm[d] - realized_on[d]) > 1 for d in held_days)
    s = r.summary()
    assert s["risk_basis"] == "mtm" and "closed_max_dd_pct" in s
    assert r.summary(r.trades[:1])["risk_basis"] == "exit_date"


def test_mtm_drawdown_sees_interim_loss_exit_booking_hides():
    from ai_automator.backtest.engine import PlaybookResult, PlaybookTrade

    days = [date(2025, 1, 6), date(2025, 1, 7), date(2025, 1, 8)]
    t = PlaybookTrade(
        trading_date=days[2], underlying="NIFTY", strategy="X", direction="BULLISH",
        structure="debit_spread", entry_time=None, exit_time=None, lots=1,
        entry_credit_or_debit=1.0, gross_pnl_inr=1_000.0, charges_inr=0.0, exit_reason="T",
        entry_date=days[0],
    )  # fmt: skip
    r = PlaybookResult(
        "t", days, [t], 400_000.0, equity_mtm=dict(zip(days, [0.0, -6_000.0, 1_000.0], strict=True))
    )
    s = r.summary()
    assert s["closed_max_dd_pct"] == 0.0
    assert s["max_dd_pct"] == 1.5 and s["worst_day_inr"] == -6_000


def test_live_parity_liquidity_and_next_open_fill(tmp_path):
    thin, _ = _synthetic(tmp_path, 40, option_oi=100)
    r = _run(thin)
    assert not r.trades
    assert any("fails liquidity" in m for _s, ms in r.gate_rejections for m in ms)
    assert _run(thin, live_parity=False).trades

    path, _ = _synthetic(tmp_path, 40)
    r = _run(path, entry_fill="next_open")
    assert r.trades
    # never filled on the 15:15 print the decision saw
    assert all((t.entry_time.hour, t.entry_time.minute) == (9, 15) for t in r.trades)


def test_leg_missing_from_data_is_priced_at_todays_spot_not_a_stale_quote():
    from types import SimpleNamespace

    from ai_automator.backtest.engine import _mark_cost_to_close
    from ai_automator.execution_models import OrderSide
    from ai_automator.models import OptionType

    snap = pd.Timestamp("2020-03-18 15:15", tz="Asia/Kolkata")
    spot = pd.DataFrame({"close": [8_500.0]}, index=[snap])
    pe = OptionType.PE
    legs = [
        SimpleNamespace(symbol="L", strike=10_500.0, option_type=pe, side=OrderSide.BUY),
        SimpleNamespace(symbol="S", strike=10_400.0, option_type=pe, side=OrderSide.SELL),
    ]
    # both legs left the strike window; their last quotes are from different, older days
    o = SimpleNamespace(
        pos=SimpleNamespace(legs=legs, underlying="NIFTY"),
        last_q={"L": (1_400.0, 1_410.0, 1_407.0), "S": (215.0, 217.0, 216.0)},
    )
    mkt = SimpleNamespace(
        quote={}, closed=lambda *_a, **_k: spot, leg_half_spread=lambda _s, _v, _t: 10.0
    )
    value = _mark_cost_to_close(mkt, o, snap)
    assert 0 <= value <= 100  # a 100-point put spread, deep in the money
    assert value == pytest.approx(100 - 2 * 10.0)
