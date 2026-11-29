"""Option chain liquidity gate and ATM ± N contract menu builder."""

from __future__ import annotations

from ai_automator.config import LiquidityConfig
from ai_automator.models import LiquidityGateResult, OptionChainSnapshot, OptionContract, OptionType


def evaluate_liquidity_and_build_menu(
    chain: OptionChainSnapshot | None,
    config: LiquidityConfig,
) -> LiquidityGateResult:
    """Filter illiquid option chains and extract liquid ATM ± N contracts."""
    if chain is None or not chain.contracts:
        return LiquidityGateResult(passed=False, reason="Missing or empty option chain")

    strikes = sorted({c.strike for c in chain.contracts})
    if not strikes:
        return LiquidityGateResult(passed=False, reason="No strikes in option chain")

    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - chain.spot_price))
    atm_strike = strikes[atm_idx]
    low_idx = max(0, atm_idx - config.strike_window)
    high_idx = min(len(strikes) - 1, atm_idx + config.strike_window)
    window_strikes = set(strikes[low_idx : high_idx + 1])

    window_contracts = [c for c in chain.contracts if c.strike in window_strikes]
    atm_contracts = [c for c in window_contracts if c.strike == atm_strike]
    if not atm_contracts:
        return LiquidityGateResult(
            passed=False,
            reason=f"No contracts at ATM strike {atm_strike}",
            atm_strike=atm_strike,
        )

    atm_ce = [c for c in atm_contracts if c.option_type == OptionType.CE]
    atm_pe = [c for c in atm_contracts if c.option_type == OptionType.PE]
    if not atm_ce or not atm_pe:
        return LiquidityGateResult(
            passed=False,
            reason=f"Incomplete ATM CE/PE pair at {atm_strike}",
            atm_strike=atm_strike,
        )

    atm_spreads = [c.bid_ask_spread_pct for c in atm_contracts]
    avg_atm_spread = sum(atm_spreads) / len(atm_spreads)
    if any(c.bid <= 0 or c.ask < c.bid for c in atm_contracts):
        return LiquidityGateResult(
            passed=False,
            reason=f"Invalid/missing ATM bid-ask quotes at {atm_strike}",
            atm_strike=atm_strike,
            avg_atm_spread_pct=round(avg_atm_spread, 3),
        )

    if avg_atm_spread > config.max_bid_ask_spread_pct:
        return LiquidityGateResult(
            passed=False,
            reason=(
                f"ATM spread {avg_atm_spread:.2f}% exceeds limit "
                f"{config.max_bid_ask_spread_pct:.2f}%"
            ),
            atm_strike=atm_strike,
            avg_atm_spread_pct=round(avg_atm_spread, 3),
        )

    if any(c.oi < config.min_atm_oi for c in atm_contracts):
        min_oi = min(c.oi for c in atm_contracts)
        return LiquidityGateResult(
            passed=False,
            reason=f"ATM OI {min_oi} below minimum {config.min_atm_oi}",
            atm_strike=atm_strike,
            avg_atm_spread_pct=round(avg_atm_spread, 3),
        )

    if any(c.volume < config.min_atm_volume for c in atm_contracts):
        min_vol = min(c.volume for c in atm_contracts)
        return LiquidityGateResult(
            passed=False,
            reason=f"ATM volume {min_vol} below minimum {config.min_atm_volume}",
            atm_strike=atm_strike,
            avg_atm_spread_pct=round(avg_atm_spread, 3),
        )

    liquid_menu: list[OptionContract] = []
    for c in sorted(window_contracts, key=lambda x: (x.strike, x.option_type.value)):
        if c.bid <= 0 or c.ask < c.bid:
            continue
        if c.ltp < config.min_option_ltp:
            continue
        if c.bid_ask_spread_pct > config.max_bid_ask_spread_pct:
            continue
        if c.delta is not None and not (
            config.min_abs_delta <= abs(c.delta) <= config.max_abs_delta
        ):
            continue
        liquid_menu.append(c)

    if not liquid_menu:
        return LiquidityGateResult(
            passed=False,
            reason="No contracts inside ATM window passed LTP/spread/delta filters",
            atm_strike=atm_strike,
            avg_atm_spread_pct=round(avg_atm_spread, 3),
        )

    return LiquidityGateResult(
        passed=True,
        reason="OK",
        atm_strike=atm_strike,
        avg_atm_spread_pct=round(avg_atm_spread, 3),
        liquid_menu=liquid_menu,
    )
