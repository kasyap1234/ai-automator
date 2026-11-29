"""Tests for 0DTE auto-roll expiry selection and option chain liquidity gate."""

from __future__ import annotations

from datetime import date, datetime

from ai_automator.config import ExpiryConfig, LiquidityConfig
from ai_automator.data.provider import IST
from ai_automator.models import (
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    UnderlyingUniverseItem,
)
from ai_automator.scanner.expiry import select_valid_expiry
from ai_automator.scanner.liquidity import evaluate_liquidity_and_build_menu


def _build_chain(
    underlying: str,
    spot: float,
    expiry: date,
    spread_pct: float = 0.5,
    oi: int = 100_000,
    volume: int = 5_000,
) -> OptionChainSnapshot:
    step = 50.0 if spot > 10000 else 20.0
    atm = round(spot / step) * step
    contracts: list[OptionContract] = []
    for offset in range(-6, 7):
        strike = atm + offset * step
        for opt in (OptionType.CE, OptionType.PE):
            mid = max(20.0, 150.0 - abs(offset) * 15.0)
            half = mid * (spread_pct / 200.0)
            delta = 0.5 if offset == 0 else (0.25 if abs(offset) <= 4 else 0.08)
            if opt == OptionType.PE:
                delta = -delta
            contracts.append(
                OptionContract(
                    symbol=f"{underlying}_{int(strike)}_{opt.value}",
                    underlying=underlying,
                    expiry=expiry,
                    strike=strike,
                    option_type=opt,
                    ltp=round(mid, 2),
                    bid=round(mid - half, 2),
                    ask=round(mid + half, 2),
                    oi=oi,
                    oi_change=oi // 10,
                    volume=volume,
                    iv=14.5,
                    delta=delta,
                    lot_size=50,
                )
            )
    return OptionChainSnapshot(
        underlying=underlying,
        spot_price=spot,
        futures_price=spot + 25.0,
        futures_oi=500_000,
        futures_oi_change=25_000,
        timestamp=datetime(2026, 11, 26, 10, 15, tzinfo=IST),
        expiry=expiry,
        contracts=contracts,
    )


def test_index_0dte_rolls_to_next_weekly() -> None:
    nifty = UnderlyingUniverseItem(symbol="NIFTY", is_index=True, has_weekly_expiry=True)
    today = date(2026, 11, 26)
    expiries = [date(2026, 11, 26), date(2026, 12, 3), date(2026, 12, 10)]
    res = select_valid_expiry(nifty, expiries, today, ExpiryConfig(auto_roll_0dte=True))
    assert res == (date(2026, 12, 3), 7)


def test_monthly_stock_rolls_early_within_2_dte() -> None:
    rel = UnderlyingUniverseItem(symbol="RELIANCE", is_index=False)
    expiries = [date(2026, 11, 26), date(2026, 12, 31)]
    cfg = ExpiryConfig(auto_roll_0dte=True, stock_monthly_roll_dte=2)

    # DTE=2 -> must roll to Dec 31
    res_dte2 = select_valid_expiry(rel, expiries, date(2026, 11, 24), cfg)
    assert res_dte2 == (date(2026, 12, 31), 37)

    # DTE=5 -> keeps current monthly expiry
    res_dte5 = select_valid_expiry(rel, expiries, date(2026, 11, 21), cfg)
    assert res_dte5 == (date(2026, 11, 26), 5)


def test_liquidity_gate_passes_tight_chain_and_rejects_wide_spread_or_low_oi() -> None:
    cfg = LiquidityConfig()
    exp = date(2026, 12, 3)

    good = _build_chain("NIFTY", 24000.0, exp, spread_pct=0.4, oi=150_000, volume=10_000)
    res_good = evaluate_liquidity_and_build_menu(good, cfg)
    assert res_good.passed is True
    assert res_good.atm_strike == 24000.0
    # Extreme ±5/±6 delta=0.08 contracts are excluded by delta range
    assert all(0.15 <= abs(c.delta or 0.5) <= 0.75 for c in res_good.liquid_menu)

    wide = _build_chain("ILLIQUID", 1000.0, exp, spread_pct=3.5, oi=150_000, volume=10_000)
    res_wide = evaluate_liquidity_and_build_menu(wide, cfg)
    assert res_wide.passed is False
    assert "exceeds limit" in res_wide.reason

    thin = _build_chain("THIN", 1000.0, exp, spread_pct=0.4, oi=5_000, volume=10_000)
    res_thin = evaluate_liquidity_and_build_menu(thin, cfg)
    assert res_thin.passed is False
    assert "below minimum" in res_thin.reason
