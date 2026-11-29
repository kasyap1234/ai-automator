"""Pillar 2: Derivatives, Futures OI buildup, Option OI walls, PCR & Max Pain."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime

import pandas as pd

from ai_automator.models import (
    DerivativesSummary,
    OIBuildup,
    OptionChainSnapshot,
    OptionType,
    StrikeOIWall,
)


def compute_max_pain(chain: OptionChainSnapshot) -> float | None:
    """Compute exact Max Pain strike minimizing total buyer intrinsic payout at expiry."""
    if not chain.contracts:
        return None

    ce_oi_by_strike: dict[float, int] = defaultdict(int)
    pe_oi_by_strike: dict[float, int] = defaultdict(int)
    for c in chain.contracts:
        if c.option_type == OptionType.CE:
            ce_oi_by_strike[c.strike] += c.oi
        else:
            pe_oi_by_strike[c.strike] += c.oi

    strikes = sorted({c.strike for c in chain.contracts})
    if not strikes:
        return None

    best_strike = strikes[0]
    min_pain = float("inf")
    for candidate in strikes:
        total_pain = 0.0
        for strike, oi in ce_oi_by_strike.items():
            if candidate > strike:
                total_pain += (candidate - strike) * oi
        for strike, oi in pe_oi_by_strike.items():
            if candidate < strike:
                total_pain += (strike - candidate) * oi
        if total_pain < min_pain:
            min_pain = total_pain
            best_strike = candidate
    return best_strike


def classify_oi_buildup(
    intraday_price_change_pct: float,
    futures_oi_change: int | None,
) -> OIBuildup:
    """Classify Futures OI buildup using price change and OI change signs."""
    if futures_oi_change is None or futures_oi_change == 0:
        return OIBuildup.NEUTRAL
    if intraday_price_change_pct > 0.1 and futures_oi_change > 0:
        return OIBuildup.LONG_BUILDUP
    if intraday_price_change_pct < -0.1 and futures_oi_change > 0:
        return OIBuildup.SHORT_BUILDUP
    if intraday_price_change_pct > 0.1 and futures_oi_change < 0:
        return OIBuildup.SHORT_COVERING
    if intraday_price_change_pct < -0.1 and futures_oi_change < 0:
        return OIBuildup.LONG_UNWINDING
    return OIBuildup.NEUTRAL


def compute_realized_vol_20d(candles_1d: pd.DataFrame | None) -> float | None:
    """Compute annualized 20-day close-to-close realized volatility (%)."""
    if candles_1d is None or len(candles_1d) < 6 or "close" not in candles_1d.columns:
        return None
    closes = pd.to_numeric(candles_1d["close"], errors="coerce").dropna().tail(21)
    if len(closes) < 6:
        return None
    log_rets: list[float] = []
    vals = closes.to_list()
    for i in range(1, len(vals)):
        if vals[i - 1] > 0 and vals[i] > 0:
            log_rets.append(math.log(vals[i] / vals[i - 1]))
    if len(log_rets) < 5:
        return None
    mean_r = sum(log_rets) / len(log_rets)
    var = sum((r - mean_r) ** 2 for r in log_rets) / max(1, len(log_rets) - 1)
    return round(math.sqrt(var) * math.sqrt(252.0) * 100.0, 2)


def analyze_derivatives(
    chain: OptionChainSnapshot | None,
    intraday_price_change_pct: float = 0.0,
    candles_1d: pd.DataFrame | None = None,
    now_ist: datetime | None = None,
) -> DerivativesSummary:
    """Analyze futures basis, OI walls, PCR, Max Pain, IV skew, and score."""
    if chain is None or not chain.contracts:
        return DerivativesSummary(score=25.0)

    basis: float | None = None
    basis_pct: float | None = None
    if chain.futures_price is not None and chain.spot_price > 0:
        basis = round(chain.futures_price - chain.spot_price, 2)
        basis_pct = round((basis / chain.spot_price) * 100.0, 3)

    buildup = classify_oi_buildup(intraday_price_change_pct, chain.futures_oi_change)

    ce_contracts = [c for c in chain.contracts if c.option_type == OptionType.CE]
    pe_contracts = [c for c in chain.contracts if c.option_type == OptionType.PE]

    ce_above = [c for c in ce_contracts if c.strike >= chain.spot_price * 0.995] or ce_contracts
    pe_below = [c for c in pe_contracts if c.strike <= chain.spot_price * 1.005] or pe_contracts

    call_wall_c = max(ce_above, key=lambda c: c.oi, default=None)
    put_wall_c = max(pe_below, key=lambda c: c.oi, default=None)

    call_wall = (
        StrikeOIWall(strike=call_wall_c.strike, oi=call_wall_c.oi, oi_change=call_wall_c.oi_change)
        if call_wall_c
        else None
    )
    put_wall = (
        StrikeOIWall(strike=put_wall_c.strike, oi=put_wall_c.oi, oi_change=put_wall_c.oi_change)
        if put_wall_c
        else None
    )

    total_ce_oi = sum(c.oi for c in ce_contracts)
    total_pe_oi = sum(c.oi for c in pe_contracts)
    total_ce_vol = sum(c.volume for c in ce_contracts)
    total_pe_vol = sum(c.volume for c in pe_contracts)

    pcr_oi = round(total_pe_oi / total_ce_oi, 3) if total_ce_oi > 0 else None
    pcr_vol = round(total_pe_vol / total_ce_vol, 3) if total_ce_vol > 0 else None
    max_pain = compute_max_pain(chain)

    strikes = sorted({c.strike for c in chain.contracts})
    atm_strike = min(strikes, key=lambda s: abs(s - chain.spot_price))
    atm_ce = next((c for c in ce_contracts if c.strike == atm_strike), None)
    atm_pe = next((c for c in pe_contracts if c.strike == atm_strike), None)

    atm_ivs = [c.iv for c in (atm_ce, atm_pe) if c is not None and c.iv is not None]
    atm_iv = round(sum(atm_ivs) / len(atm_ivs), 2) if atm_ivs else None
    iv_skew: float | None = None
    if atm_ce and atm_pe and atm_ce.iv is not None and atm_pe.iv is not None:
        iv_skew = round(atm_pe.iv - atm_ce.iv, 2)

    hv_20d = compute_realized_vol_20d(candles_1d)
    iv_hv_spread: float | None = None
    vol_regime = "UNKNOWN"
    if atm_iv is not None and hv_20d is not None:
        iv_hv_spread = round(atm_iv - hv_20d, 2)
        if iv_hv_spread <= -2.0:
            vol_regime = "CHEAP_IV"
        elif iv_hv_spread >= 2.0:
            vol_regime = "RICH_IV"
        else:
            vol_regime = "FAIR_IV"

    atm_straddle_price: float | None = None
    if atm_ce is not None and atm_pe is not None:
        ce_px = atm_ce.mid_price if atm_ce.mid_price > 0 else atm_ce.ltp
        pe_px = atm_pe.mid_price if atm_pe.mid_price > 0 else atm_pe.ltp
        if ce_px > 0 and pe_px > 0:
            atm_straddle_price = round(ce_px + pe_px, 2)

    implied_move_pts: float | None = None
    implied_move_pct: float | None = None
    if atm_iv is not None and chain.spot_price > 0:
        ref_ts = now_ist or chain.timestamp
        rem_mins = max(
            15.0,
            min(375.0, (15 * 60 + 30) - (ref_ts.hour * 60 + ref_ts.minute)),
        )
        rem_frac_year = (rem_mins / 375.0) / 252.0
        implied_move_pts = round(chain.spot_price * (atm_iv / 100.0) * math.sqrt(rem_frac_year), 2)
        implied_move_pct = round((implied_move_pts / chain.spot_price) * 100.0, 2)

    top_oi_changes = sorted(
        chain.contracts,
        key=lambda c: abs(c.oi_change),
        reverse=True,
    )[:4]
    top_oi_summary = [
        {
            "strike": c.strike,
            "type": c.option_type.value,
            "oi_change": c.oi_change,
            "oi": c.oi,
        }
        for c in top_oi_changes
        if c.oi_change != 0
    ]

    triggers: list[str] = []
    if buildup in {OIBuildup.LONG_BUILDUP, OIBuildup.SHORT_BUILDUP}:
        triggers.append(buildup.value)
    if top_oi_changes and top_oi_changes[0].oi > 0:
        ratio = abs(top_oi_changes[0].oi_change) / top_oi_changes[0].oi
        if ratio >= 0.25:
            triggers.append("OI_SPIKE")

    score = 45.0
    if buildup in {OIBuildup.LONG_BUILDUP, OIBuildup.SHORT_BUILDUP}:
        score += 20.0
    elif buildup in {OIBuildup.SHORT_COVERING, OIBuildup.LONG_UNWINDING}:
        score += 12.0
    if pcr_oi is not None and (pcr_oi >= 1.25 or pcr_oi <= 0.75):
        score += 12.0
    if "OI_SPIKE" in triggers:
        score += 10.0
    if call_wall and put_wall:
        score += 8.0
    score = max(0.0, min(100.0, round(score, 2)))

    return DerivativesSummary(
        futures_basis=basis,
        futures_basis_pct=basis_pct,
        futures_oi_buildup=buildup,
        call_oi_wall=call_wall,
        put_oi_wall=put_wall,
        top_oi_change_strikes=top_oi_summary,
        pcr_oi=pcr_oi,
        pcr_volume=pcr_vol,
        max_pain=max_pain,
        atm_iv=atm_iv,
        hv_20d=hv_20d,
        iv_hv_spread=iv_hv_spread,
        vol_regime=vol_regime,
        atm_straddle_price=atm_straddle_price,
        implied_move_remaining_pts=implied_move_pts,
        implied_move_remaining_pct=implied_move_pct,
        iv_skew=iv_skew,
        triggers=triggers,
        score=score,
    )
