"""Synthetic-data tests for ai_automator.backtest.stock_factors."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ai_automator.backtest import stock_factors as sf


def _bdays(n: int, start: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _panel(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c, v in (("settle", 0.0), ("oi", 1.0), ("contracts", 100.0), ("turnover", 1e8)):
        if c not in df:
            df[c] = v
    if "lot_size" not in df:
        df["lot_size"] = 100.0
    df["lot_actual"] = True
    return df


def _two_contract_panel(n: int = 40, premium: float = 0.05, exp1_i: int = 20) -> pd.DataFrame:
    """Near contract expires at session ``exp1_i``; next contract trades at a fixed premium, so
    switching series creates a +5% gap that must never reach returns."""
    days = _bdays(n)
    exp1, exp2 = days[exp1_i], days[n - 1] + pd.Timedelta(days=30)
    rows = []
    for i, d in enumerate(days):
        base = 100.0 * (1.001**i)  # +0.1% a day
        for exp, prem in ((exp1, 0.0), (exp2, premium)):
            if exp == exp1 and i > exp1_i:
                continue
            px = base * (1 + prem)
            rows.append(
                {"date": d, "symbol": "AAA", "expiry": exp, "open": px, "high": px,
                 "low": px, "close": px}
            )  # fmt: skip
    return _panel(rows)


def test_same_contract_returns_ignore_roll_gap():
    cd = sf.build_continuous(_two_contract_panel())
    s = cd.symbols.index("AAA")
    r = cd.r_cc[:, s]
    avail = cd.avail[:, s]
    n = len(r)
    assert avail[1 : n - 3].all()  # last 3 sessions: no later contract in this toy panel
    # near contract rolls at the close 3 sessions before expiry (session 17)
    roll_day = 20 - sf.ROLL_SESSIONS_BEFORE_EXPIRY
    assert cd.roll_after[roll_day, s]
    assert cd.held_exp[roll_day, s] != cd.held_exp[roll_day + 1, s]
    # every daily return is the clean +0.1%, including the day after the roll (+5% premium gap
    # between contracts must not appear)
    assert np.allclose(r[1 : n - 3], 0.001, atol=1e-9)
    assert abs(r[: n - 3]).max() < 0.002


def test_roll_happens_three_sessions_before_expiry():
    cd = sf.build_continuous(_two_contract_panel())
    s = cd.symbols.index("AAA")
    near = cd.held_exp[:, s]
    first = near[0]
    last_near_day = int(np.nonzero(near == first)[0].max())
    assert last_near_day == 20 - sf.ROLL_SESSIONS_BEFORE_EXPIRY


def test_split_detection_excludes_split_not_crash():
    n = 40
    days = _bdays(n)
    exp = days[-1] + pd.Timedelta(days=10)
    rows = []
    for sym, shocks in (("SPLIT", {10: 0.5}), ("CRASH", {10: 0.70})):
        px = 100.0
        for i, d in enumerate(days):
            px *= shocks.get(i, 1.0)
            lot = 100.0 if (sym == "CRASH" or i < 10) else 200.0
            rows.append(
                {"date": d, "symbol": sym, "expiry": exp, "open": px, "high": px, "low": px,
                 "close": px, "lot_size": lot}
            )  # fmt: skip
    cd = sf.build_continuous(_panel(rows))
    flagged = {(sym, dt) for sym, dt, *_ in cd.ca_excluded}
    assert ("SPLIT", str(days[10].date())) in flagged
    assert not any(sym == "CRASH" for sym, _ in flagged)
    s_split, s_crash = cd.symbols.index("SPLIT"), cd.symbols.index("CRASH")
    assert cd.r_cc[10, s_split] == 0.0  # excluded
    assert abs(cd.r_cc[10, s_crash] - (-0.30)) < 1e-9  # genuine crash stays in
    assert cd.n_big_remaining == 1


def test_fraction_and_lot_helpers():
    assert sf.fraction_ratio(0.5004) and sf.fraction_ratio(0.1002) and sf.fraction_ratio(2 / 3)
    assert not sf.fraction_ratio(0.76) and not sf.fraction_ratio(0.80)  # crash-like ratios
    assert sf.lot_confirms(0.5, 200.0, 100.0)
    assert not sf.lot_confirms(0.5, 100.0, 100.0)
    assert not sf.lot_confirms(0.5, 400.0, 100.0)  # lot moved the wrong way for value


def _score_cd(n_t: int = 400, n_s: int = 30, seed: int = 0) -> sf.ContinuousData:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.015, size=(n_t, n_s))
    close = 100 * np.cumprod(1 + r, axis=0)
    open_ = np.vstack([np.full((1, n_s), 100.0), close[:-1]]) * 1.001
    prev = np.vstack([np.full((1, n_s), np.nan), close[:-1]])
    zeros = np.zeros((n_t, n_s))
    dates = pd.bdate_range("2020-01-01", periods=n_t)
    month_end = dates.to_series().groupby(dates.to_period("M")).transform("max")
    held = np.repeat(month_end.to_numpy().astype("datetime64[ns]").astype("int64")[:, None], n_s, 1)
    return sf.ContinuousData(
        dates=dates,
        symbols=[f"S{i}" for i in range(n_s)],
        open_=open_, close=close, r_co=zeros.copy(), r_oc=zeros.copy(), r_cc=r,
        prev_close=prev, avail=np.ones((n_t, n_s), bool), ca_mask=np.zeros((n_t, n_s), bool),
        turnover=np.full((n_t, n_s), 1e8) * (1 + np.arange(n_s)), lot=np.full((n_t, n_s), 100.0),
        held_exp=held, roll_after=np.zeros((n_t, n_s), bool),
        ca_excluded=[], n_big_remaining=0, n_returns=n_t * n_s, n_missing_days=0,
    )  # fmt: skip


def test_signal_at_t_uses_no_future_data():
    cd = _score_cd()
    base = sf.compute_signals(cd)
    t = 300
    cd2 = _score_cd()
    cd2.r_cc[t + 1 :] = np.random.default_rng(9).normal(0, 0.05, size=cd2.r_cc[t + 1 :].shape)
    alt = sf.compute_signals(cd2)
    for k in sf.STRATEGIES:
        a, b = base[k][: t + 1], alt[k][: t + 1]
        assert np.allclose(a, b, equal_nan=True), k
    assert np.isfinite(base["MOM_12_1"][t]).any()
    # ranking at t also unaffected
    liq = sf.liquidity(cd)
    liq2 = sf.liquidity(cd2)
    assert sf.rank_baskets(cd, base["MOM_12_1"], liq, t) == sf.rank_baskets(
        cd2, alt["MOM_12_1"], liq2, t
    )


def test_trades_fill_at_next_open_with_next_day_return():
    cd = _score_cd()
    cd.avail[0] = False
    sig = sf.compute_signals(cd)
    liq = sf.liquidity(cd)
    tg = sf.factor_targets(cd, sig["MOM_12_1"], liq, "monthly", "LONG", capital=1e6)
    assert tg
    sig_days = set(sf.rebalance_signal_days(cd, "monthly"))
    assert {t - 1 for t in tg} <= sig_days  # every order is placed for the day after a signal
    t_first = min(tg)
    res = sf.simulate(cd, tg, "fut", half_spread=0.0)
    # nothing earned before the first fill; position exists from the fill day onward
    assert res.gross[:t_first].sum() == 0.0
    assert res.gross_exp[t_first - 1] == 0.0 and res.gross_exp[t_first] > 0
    # first day P&L is open->close of the held names only (zero r_co exposure before the fill)
    q = tg[t_first]
    expected = float(np.sum(q * cd.open_[t_first] * cd.r_oc[t_first]))
    assert abs(res.gross[t_first] - expected) < 1e-6


def test_futures_cost_function():
    m = sf.FuturesCostModel()
    n = 1_000_000.0
    d = pd.Timestamp("2023-01-02")
    sell = sf.futures_charges_inr("SELL", n, d, m)
    buy = sf.futures_charges_inr("BUY", n, d, m)
    gst = (20 + n * m.exchange_txn_pct + n * m.sebi_pct) * 0.18
    assert abs(sell - (20 + n * 0.0001 + n * m.exchange_txn_pct + n * m.sebi_pct + gst)) < 1e-6
    assert abs(buy - (20 + n * 0.00002 + n * m.exchange_txn_pct + n * m.sebi_pct + gst)) < 1e-6
    assert sf.futures_stt_rate(date(2024, 9, 30)) == 0.0001
    assert sf.futures_stt_rate(date(2024, 10, 1)) == 0.0002
    assert sf.futures_stt_rate(date(2026, 4, 1)) == 0.0005
    assert sf.futures_charges_inr("SELL", 0.0, d, m) == 0.0
    # two orders pay two brokerages
    two = sf.futures_charges_inr("BUY", np.array([n, n]), d, m)
    assert two > 2 * buy - 1e-6 and abs(two - 2 * buy) < 1e-6


def test_cash_cost_function():
    m = sf.CashCostModel()
    n = 100_000.0
    sell = sf.cash_charges_inr("SELL", n, m)
    buy = sf.cash_charges_inr("BUY", n, m)
    assert sell > n * 0.001 + 15  # STT + DP
    assert abs(buy - (n * 0.001 + n * 0.00015 + n * (m.exchange_pct + m.sebi_pct) * 1.18)) < 1e-6


def test_roll_costs_a_round_trip_and_lots_respect_margin_cap():
    cd = _score_cd()
    cd.avail[0] = False
    cd.roll_after[100:] = False
    cd.roll_after[150, :] = True
    q = np.zeros(len(cd.symbols))
    q[0] = 1000.0
    res = sf.simulate(cd, {120: q}, "fut", half_spread=0.0004)
    assert res.cost_roll[150] > 0 and res.cost_roll[149] == 0
    notional = 1000.0 * cd.close[150, 0]
    assert res.cost_roll[150] >= 2 * 0.0004 * notional
    sig = sf.compute_signals(cd)
    liq = sf.liquidity(cd)
    cap = 600_000.0  # lot value ~100 x 100 = 10k; margin cap = 0.6 x capital
    tg, st = sf.lot_targets(cd, sig["MOM_12_1"], liq, "monthly", cap)
    for u in tg.values():
        gross = float(np.sum(np.abs(u) * 100.0))  # approx price 100
        assert gross * 0.20 <= cap * 0.60 * 1.8  # price drift tolerance
    assert st["avg_positions"] > 0
