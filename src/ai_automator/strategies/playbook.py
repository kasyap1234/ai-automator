"""Deterministic multi-regime intraday options playbook + coded Devil's-Advocate checklist.

Strategies (each fires only in the regime it is built for, so the book is not one bet):
- ``TREND_ORB``      morning opening-range break continuation  -> wide debit spread
- ``TREND_PULLBACK`` trend-day pullback to EMA21(15m) resuming  -> wide debit spread
- ``RANGE_FADE``     stretched move back to session TWAP on a range day -> narrow debit spread
- ``RANGE_CONDOR``   sell premium outside the session range + OI walls on quiet days
                     -> iron condor (defined risk), managed on premium

The checklist replaces the LLM critic's four VETO conditions with exact rules:
 C1 imminent HIGH-severity event, C2 directional trade fighting BOTH 1d and 1h trend,
 C3 OI wall leaving < 1R of room to target, C4 same setup already stopped out today.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Literal

from ai_automator.execution_models import PositionDirection
from ai_automator.strategies.features import MarketContext

Structure = Literal[
    "debit_spread", "credit_spread", "iron_condor", "buy_option", "calendar", "short_strangle"
]

BULL = PositionDirection.BULLISH
BEAR = PositionDirection.BEARISH
NEUTRAL = PositionDirection.NEUTRAL


POSITIONAL_PREMIUM = {"SWING_CREDIT", "SWING_REVERSION"}
# regime premium strategies: each its own book so they can sit beside SWING_CREDIT
REGIME_PREMIUM_BOOKS = {
    "MONTHLY_CONDOR": "premium_m",
    "PANIC_PUT": "premium_v",
    "BEAR_CALL": "premium_d",
    "MONTHLY_PUT": "premium_t",
}
# breakout ensemble members: one directional book each, so lookbacks can stack on a trend
TREND_LOOKBACKS = {"SWING_TREND": 20, "SWING_TREND_10": 10, "SWING_TREND_55": 55}
POSITIONAL_DIRECTIONAL = set(TREND_LOOKBACKS)
# checklist C3 (OI wall room) applies to these intraday trend trades only; an explicit set so a
# new strategy is never vetoed just because its name happens to start with "TREND"
OI_WALL_CHECKED = frozenset({"TREND_ORB", "TREND_PULLBACK"})
# crash continuation put spread: its own directional book beside SWING_TREND
CRASH_BOOK = {"CRASH_PUT": "directional_c"}
# community-style sleeves (2026-12-05 research): their own books beside SWING_CREDIT
COMMUNITY_BOOKS = {"MANAGED_CONDOR": "premium_g", "CALENDAR": "vega"}
# Backtest-only: the live advisory tracker assumes one expiry per trade and judges premium
# targets/stops on credits only, so these cannot be alerted or shadow-scored yet.
# Laddered SWING_CREDIT (2026-12-05 research, default off): extra concurrent SWING_CREDIT
# positions per index, each in its own book. A rung fires only when the books before it are
# occupied and no SWING_CREDIT-family entry was made on that symbol today (engine-enforced via
# ladder_blocked), so the ladder adds at most one new entry per symbol per day.
SC_LADDER_BOOKS = {"SWING_CREDIT_L2": "premium_l2", "SWING_CREDIT_L3": "premium_l3"}
SC_FAMILY = ("SWING_CREDIT", *SC_LADDER_BOOKS)
BACKTEST_ONLY = frozenset({"CALENDAR", *SC_LADDER_BOOKS})
# Naked far-OTM weekly strangle (docs/strategy-review-round3-2026-12-05.md): its own book, so it
# can sit beside SWING_CREDIT on NIFTY. Undefined risk: the risk gate accepts it only when it is
# listed in risk.naked_strategies, sizes it on its premium stop and caps it at fs_max_lots.
NAKED_BOOKS = {"FAR_STRANGLE": "naked"}


def book_of(strategy: str) -> str:
    """Position slot per underlying: one intraday, one positional-premium, one positional-
    directional book may be open at once (premium decay and trend exposure are separate bets)."""
    if strategy in POSITIONAL_PREMIUM:
        return "premium"
    if strategy in SC_LADDER_BOOKS:
        return SC_LADDER_BOOKS[strategy]
    if strategy in REGIME_PREMIUM_BOOKS:
        return REGIME_PREMIUM_BOOKS[strategy]
    if strategy in CRASH_BOOK:
        return CRASH_BOOK[strategy]
    if strategy in COMMUNITY_BOOKS:
        return COMMUNITY_BOOKS[strategy]
    if strategy in NAKED_BOOKS:
        return NAKED_BOOKS[strategy]
    if strategy in POSITIONAL_DIRECTIONAL:
        lb = TREND_LOOKBACKS[strategy]
        return "directional" if lb == 20 else f"directional{lb}"
    return "intraday"


@dataclass(frozen=True)
class TradeIntent:
    strategy: str
    underlying: str
    direction: PositionDirection
    structure: Structure
    spot: float
    atr: float
    stop_low: float | None = None  # underlying invalidation (bullish / condor put side)
    stop_high: float | None = None  # underlying invalidation (bearish / condor call side)
    target: float | None = None  # underlying target for directional structures
    width_steps: int = 8  # debit: short leg distance; credit/condor: wing width
    short_call: float | None = None  # credit/condor short strikes
    short_put: float | None = None
    premium_target_pct: float | None = None  # close when this fraction of credit is captured
    premium_stop_mult: float | None = None  # close when loss >= mult x credit
    size_scale: float = 1.0
    reason: str = ""
    holding: Literal["intraday", "swing"] = "intraday"
    exit_days_before_expiry: int = 1  # swing: flatten at ~15:00 this many days before expiry
    stop_on_close_only: bool = False  # swing trend: judge the stop on the last bar of the day
    max_hold_days: int = 5
    trail_atr: float | None = None  # swing: ratchet the close-judged stop this far behind spot
    min_expiry_dte: int = 0  # pick the first expiry at least this many days out (longer holds)
    # calendar: the bought (far) leg is the first expiry at least this many days out; the sold
    # leg is the min_expiry_dte expiry, at the same strike (short_call or short_put)
    long_expiry_dte: int = 0
    # debit structures: close at +take x debit or -stop x debit (bid/ask liquidation value)
    debit_take_pct: float | None = None
    debit_stop_pct: float | None = None
    # short_strangle: undefined-risk; the plan carries the stop-based risk and this lot cap
    lots_cap: int = 50

    @property
    def book(self) -> str:
        return book_of(self.strategy)


@dataclass(frozen=True)
class PlaybookParams:
    # Off by default after backtests: RANGE_CONDOR (too little intraday theta; lost on trend
    # days), GAP_FADE (lost in both halves on indices) and SWING_REVERSION (lost in both
    # halves of the 2.4-year NSE bhavcopy test). Code kept for re-testing.
    # Intraday TREND_ORB / TREND_PULLBACK / RANGE_FADE / RS_MOMENTUM off since 2026-11-30:
    # on the Jul-Nov 2026 intraday data every stop/width/expiry variant lost Jul 29-Sep 24 and
    # Nov 21-27 (NIFTY+BANKNIFTY) and Jul 29-Sep 24 (FINNIFTY); only Sep 25-Nov 20 was green.
    # A 29-DTE wide spread also moves only ~0.13x spot intraday, so wins and losses are tiny
    # next to charges. Re-enable via runtime.rules_strategies once re-tested on more data.
    enabled: tuple[str, ...] = (
        "SWING_CREDIT",
        "SWING_TREND",
        "MONTHLY_CONDOR",
        "PANIC_PUT",
    )
    target_r: float = 2.0
    min_stop_atr: float = 1.0
    # Intraday strategies only on the indices they were backtested on (Jul-Nov 2026 5m data
    # exists for NIFTY, BANKNIFTY, FINNIFTY; never MIDCPNIFTY). None = every rules symbol.
    intraday_symbols: tuple[str, ...] | None = ("NIFTY", "BANKNIFTY", "FINNIFTY")
    # minimum days to expiry for intraday debit spreads (0 = nearest listed expiry)
    intraday_min_dte: int = 0
    # 4 strikes (not 8) and an ORB stop at the far side of the range (not the midpoint) lost
    # less in both losing periods of the Jul-Nov 2026 test, with half the drawdown
    trend_width_steps: int = 4
    # regime split on recent realised range vs 20d baseline and today's behaviour
    trend_vol_ratio_min: float = 0.9
    range_vol_ratio_max: float = 1.1
    # implied-vol regime router: breakouts fail in low-IV tapes, fades/condors fail in high-IV
    trend_min_iv: float | None = 13.0  # intraday breakouts lost when ATM IV < ~13
    range_max_iv: float | None = None
    # TREND_ORB
    orb_last_entry_min: int = 75  # minutes after 09:15 (10:30); later ORB entries were flat
    orb_break_atr: float = 0.15
    orb_stop_frac: float = 1.0  # structural stop inside the opening range: 0.5 mid, 1.0 far side
    # TREND_PULLBACK
    pb_first_entry_min: int = 120  # 11:15
    pb_last_entry_min: int = 285  # 14:00
    pb_min_trendiness: float = 0.55
    pb_min_move_atr: float = 1.5
    # RANGE_FADE
    fade_first_entry_min: int = 45  # 10:00
    fade_last_entry_min: int = 285
    fade_stretch_atr: float = 1.3
    fade_rsi_hi: float = 68.0
    fade_rsi_lo: float = 32.0
    fade_max_trendiness: float = 0.5
    fade_width_steps: int = 4
    # RANGE_CONDOR
    condor_first_entry_min: int = 75  # 10:30
    condor_last_entry_min: int = 165  # 12:00
    condor_max_trendiness: float = 0.45
    condor_max_range_atr: float = 3.5  # today's range so far, in ATR15
    condor_buffer_atr: float = 1.0  # shorts this far outside the session extreme
    condor_wing_steps: int = 4
    condor_max_dte: int = 3
    condor_take_pct: float = 0.5
    condor_stop_mult: float = 1.5
    # SWING_CREDIT (positional premium selling, overnight theta)
    sc_entry_min: int = 330  # 14:45 after 09:15
    sc_min_dte: int = 2  # 2.4y test: DTE 1 flat, 5-7 lost
    sc_max_dte: int = 5
    sc_em_mult: float = 0.8  # shorts at this many expected moves to expiry from spot
    sc_wing_steps: int = 4
    sc_take_pct: float = 0.5
    sc_stop_mult: float = 2.0
    sc_exit_days_before_expiry: int = 0  # 0 = flatten at the open on expiry day
    sc_min_iv: float | None = 11.0  # premium below ~11 IV lost money
    sc_skip_dtes: tuple[int, ...] = ()  # research: skip entries at these DTEs (default none)
    # Bear call spreads in daily downtrends: off since 2026-11-30. They lost in 2010-19
    # (41 trades, -4k) and in the 2020-26 confirmation (315 trades, -108k) while the bull put
    # and condor sides made the money; skipping them took 2020-26 from ~22%/yr (DD 19.5%) to
    # ~29%/yr (DD 14.8%). Indian index downtrends snap back too often to sell calls into.
    sc_bear_side: bool = False
    # Conditional call side (2026-12-05 research, default off = None): add the bear-call
    # side only when a condition holds. "range": regime RANGE (uptrend -> iron condor,
    # downtrend -> bear call); "below_dma": downtrend and spot below SMA50 -> bear call;
    # "rally": uptrend and spot >= 3 daily ATR above the 5-session low -> iron condor.
    sc_call_when: str | None = None
    # variance-risk-premium gate for SWING_CREDIT / MONTHLY_CONDOR: sell only when the ATM IV
    # of the traded expiry is at least this multiple of 20-session realised vol (None = off).
    # Tested 1.0 on 2010-19: SWING_CREDIT better, MONTHLY_CONDOR negative, book worse -> off.
    vrp_min_ratio: float | None = None
    # SWING_TREND (daily breakout debit spread)
    st_entry_min: int = 330
    st_min_dte: int = 3
    st_stop_datr: float = 1.0
    # Let breakouts run (since 2026-12-01): no fixed target (was 3R) and up to 10 sessions
    # (was 5); exits are the close-judged stop, max hold, or the session before expiry.
    # 2010-19 7.6 -> 10.1%/yr (DD 11.1 -> 11.9%, losing years 2 -> 1); confirmation 2020-Jul24
    # 33.9 -> 41.5%/yr (DD 10.9 both), Jul24-Nov26 27.0 -> 29.1%/yr (DD 13.3 -> 8.8%); also
    # better with intraday credit stops. docs/strategy-review-aggressive-2026-12-01.md
    st_target_r: float | None = None  # None: no fixed target (exit by stop / trail / time)
    st_width_steps: int = 8
    st_max_hold_days: int = 10
    st_min_iv: float | None = None  # positional breakouts worked across IV regimes
    st_stop_close_only: bool = True
    # trend-quality filters: flat months were where SWING_TREND lost (2.4y walk-forward)
    st_min_break_datr: float = 0.5  # close beyond the 20d extreme by this many d_ATR
    st_min_vol_ratio: float | None = None  # 5d/20d range expansion required
    st_strict_d_trend: bool = True  # require d_trend aligned (not merely non-opposed)
    st_trail_datr: float | None = None  # trailing stop distance in d_ATR, judged on closes
    st_expiry_min_dte: int = 10  # later expiry: ~same return, half the drawdown (2.4y test)
    st_ensemble_scale: float = 1.0  # size of each breakout-ensemble member
    st_regime_gate: bool = False  # only take breakouts the regime classifier calls a trend
    # upside breakouts only. Downside breaks lost in 8 of 10 years 2010-19 (-39k), but they
    # made +35k in 2020-26 (2020 crash, 2022) and long-only failed that confirmation -> off
    st_long_only: bool = False
    # Regime premium strategies (round, pre-set values; see features.MarketContext.regime)
    # MONTHLY_CONDOR (RANGE): ~1 expected move out on a 25-45 DTE expiry, out by 7 DTE
    mc_dte: tuple[int, int] = (25, 45)
    mc_em_mult: float = 1.0
    mc_exit_days_before_expiry: int = 7
    # PANIC_PUT (HIGH_VOL, below SMA50, today green): sell the fear with a put spread
    pp_dte: tuple[int, int] = (7, 30)
    pp_em_mult: float = 1.0
    # BEAR_CALL (TREND_DOWN, today red): call spread above the market
    bc_dte: tuple[int, int] = (7, 30)
    bc_em_mult: float = 1.0
    rp_wing_em: float = 0.25  # wing width as a fraction of the expected move (>= 4 strikes)
    rp_take_pct: float = 0.5
    rp_stop_mult: float = 2.0
    rp_max_hold_days: int = 20
    # price regime credit strikes off the ATM IV of the expiry actually traded, not the front
    # week's. Off: on 2010-19 it cut PANIC_PUT (front IV is higher in a panic, so the front
    # week's IV places the short put further out - a useful accident) and the book returned less
    rp_term_iv: bool = False
    # MONTHLY_PUT (TREND_UP): monthly bull put spread ~1 EM below, managed like the condor.
    # Passed 2010-19 + 2020-26 (see docs/strategy-review-2026-11-30.md); off until enabled.
    tp_dte: tuple[int, int] = (25, 45)
    tp_em_mult: float = 1.0
    # MANAGED_CONDOR: the TradingQnA / tastytrade routine (2026-12-05 research). Iron condor
    # ~1 expected move out (about 16 delta) on the monthly expiry 35-60 days out, every
    # regime; take 50% of the credit, close at a loss of 2x the credit, out at 21 DTE.
    mg_dte: tuple[int, int] = (35, 60)
    mg_em_mult: float = 1.0
    mg_exit_dte: int = 21
    mg_take_pct: float = 0.5
    mg_stop_mult: float = 2.0
    mg_spot_stop: bool = False  # also stop when spot closes through a short strike
    mg_put_only: bool = False  # bull put spread instead of the condor
    mg_monthly_only: bool = True  # monthly expiries only (the liquid far-dated contracts)
    # CALENDAR: sell the ATM option of the monthly 21-40 days out, buy the same strike on the
    # first monthly at least 21 days later. Long vega: the one common option trade that
    # should earn when short premium loses. Out 7 days before the sold expiry.
    cal_short_dte: tuple[int, int] = (21, 40)
    cal_gap_days: int = 21
    cal_monthly_only: bool = True
    cal_min_iv: float | None = None
    cal_max_iv: float | None = None  # community: calendars when IV is low
    cal_take_pct: float = 0.25
    cal_stop_pct: float = 0.4
    cal_stop_em: float | None = None  # spot stop at strike +/- this many sold-expiry EMs
    cal_exit_dte: int = 7
    cal_max_hold_days: int = 30
    # CRASH_PUT (HIGH_VOL, below SMA50, fresh 20d closing low, red day): bear put debit spread.
    # Rejected: lost in 7 of 10 years 2010-19 (PF 0.24) - Indian selloffs bounce. Kept off.
    cp_stop_datr: float = 1.0
    cp_target_r: float = 3.0
    cp_max_hold_days: int = 5
    # FAR_STRANGLE (naked far-OTM weekly strangle, community "Friday 5-delta strangle";
    # docs/strategy-review-round3-2026-12-05.md): at the 15:15 decision fs_sessions sessions
    # before the nearest expiry, sell the CE and PE fs_em_mult expected moves from spot
    # (1.6 EM ~ 2x the ATM straddle ~ 5 delta); close when the loss reaches fs_stop_mult x the
    # credit (cost to close = 3x credit), else at the expiry-day open. NIFTY only: the only
    # NSE index with weeklies now, and INR 4L carries one naked lot.
    fs_sessions: int = 2
    fs_em_mult: float = 1.6
    fs_stop_mult: float = 2.0
    fs_min_iv: float | None = None
    fs_symbols: tuple[str, ...] = ("NIFTY",)
    fs_max_lots: int = 1
    # per-strategy risk weights; 1.0 = full max_risk_per_trade_pct. Positional weights are
    # inverse weekly-P&L volatility measured on 2010-2019 only (then confirmed on 2020-2026);
    # intraday strategies stay at their previously tested ~2.5% of capital (0.36 x 7%).
    size_scales: tuple[tuple[str, float], ...] = (
        ("SWING_CREDIT", 0.98),
        ("SWING_CREDIT_L2", 0.98),
        ("SWING_CREDIT_L3", 0.98),
        ("SWING_TREND", 0.25),
        ("MONTHLY_CONDOR", 0.52),
        ("PANIC_PUT", 1.0),
        ("MONTHLY_PUT", 0.52),
        ("CRASH_PUT", 0.25),
        ("MANAGED_CONDOR", 0.52),
        ("CALENDAR", 1.0),  # sized on the whole debit; the debit stop loses ~0.4 of it
        ("FAR_STRANGLE", 1.0),  # sized on the stop loss, capped at fs_max_lots
        ("TREND_ORB", 0.36),
        ("TREND_PULLBACK", 0.36),
        ("RANGE_FADE", 0.36),
        ("RS_MOMENTUM", 0.36),
        ("GAP_FADE", 0.36),
        ("RANGE_CONDOR", 0.36),
    )
    # GAP_FADE (intraday): failed opening gap back toward previous close
    gf_min_gap_pct_index: float = 0.5
    gf_min_gap_pct_stock: float = 1.0
    gf_first_entry_min: int = 15  # 09:30
    gf_last_entry_min: int = 60  # 10:15
    gf_width_steps: int = 6
    # SWING_REVERSION (positional): dip/rally to a 5-session extreme inside a daily trend
    sr_entry_min: int = 330
    sr_min_dte: int = 2
    sr_max_dte: int = 10
    sr_em_mult: float = 0.6
    sr_wing_steps: int = 4
    sr_take_pct: float = 0.5
    sr_stop_mult: float = 2.0
    # RS_MOMENTUM (stocks, intraday): relative strength vs NIFTY with own breakout
    rs_min_pct: float = 1.0
    rs_first_entry_min: int = 45  # 10:00
    rs_last_entry_min: int = 225  # 13:00
    # checklist
    event_block_minutes: int = 60
    # Skip C2 for CONTRARIAN strategies. Off: it helped on 2010-19 but failed the 2020-26
    # confirmation - C2 is what stopped PANIC_PUT selling puts into the March 2020 crash.
    c2_exempt_contrarian: bool = False
    premium_event_block_days: int = 0  # >0: no new positional credit within N days of a HIGH event
    wall_room_r: float = 1.0
    checklist: bool = True


@dataclass
class DayMemory:
    """Per-day facts the checklist needs (C4) and one-shot strategy bookkeeping."""

    stopped: set[tuple[str, str, str]] = field(default_factory=set)  # (sym, strategy, dir)
    fired: dict[tuple[str, str], int] = field(default_factory=dict)  # (sym, strategy) -> n


@dataclass(frozen=True)
class EventWindow:
    when: datetime
    scope: str  # "MACRO" or a symbol
    severity: str


def _iv_ok_for_trend(ctx: MarketContext, p: PlaybookParams) -> bool:
    # The IV router was calibrated on index ATM IV; single-stock IV lives on a different scale.
    if not ctx.is_index:
        return True
    return p.trend_min_iv is None or ctx.atm_iv is None or ctx.atm_iv >= p.trend_min_iv


def _iv_ok_for_range(ctx: MarketContext, p: PlaybookParams) -> bool:
    return p.range_max_iv is None or ctx.atm_iv is None or ctx.atm_iv <= p.range_max_iv


def _directional_levels(
    ctx: MarketContext, direction: PositionDirection, structural_stop: float, p: PlaybookParams
) -> tuple[float, float]:
    floor = p.min_stop_atr * ctx.atr15
    if direction == BULL:
        stop = min(structural_stop, ctx.spot - floor)
        return stop, ctx.spot + p.target_r * (ctx.spot - stop)
    stop = max(structural_stop, ctx.spot + floor)
    return stop, ctx.spot - p.target_r * (stop - ctx.spot)


def _trend_orb(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    if ctx.orb_high is None or ctx.minutes_since_open > p.orb_last_entry_min:
        return None
    if ctx.minutes_since_open < 15 or ctx.vol_ratio < p.trend_vol_ratio_min:
        return None
    if not _iv_ok_for_trend(ctx, p):
        return None
    brk = p.orb_break_atr * ctx.atr15
    up = (
        ctx.spot > ctx.orb_high + brk
        and ctx.ema9_15 > ctx.ema21_15
        and ctx.spot > ctx.twap
        and ctx.h1_trend >= 0
    )
    dn = (
        ctx.spot < ctx.orb_low - brk
        and ctx.ema9_15 < ctx.ema21_15
        and ctx.spot < ctx.twap
        and ctx.h1_trend <= 0
    )
    if not (up or dn):
        return None
    direction = BULL if up else BEAR
    rng = ctx.orb_high - ctx.orb_low
    structural = ctx.orb_high - p.orb_stop_frac * rng if up else ctx.orb_low + p.orb_stop_frac * rng
    stop, target = _directional_levels(ctx, direction, structural, p)
    return TradeIntent(
        strategy="TREND_ORB",
        underlying=ctx.symbol,
        direction=direction,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=stop if direction == BULL else None,
        stop_high=stop if direction == BEAR else None,
        target=target,
        width_steps=p.trend_width_steps,
        reason=f"ORB {'up' if up else 'down'}-break, EMA9/21 + TWAP aligned, h1={ctx.h1_trend}",
    )


def _trend_pullback(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    m = ctx.minutes_since_open
    if not (p.pb_first_entry_min <= m <= p.pb_last_entry_min):
        return None
    if not _iv_ok_for_trend(ctx, p):
        return None
    move = ctx.spot - ctx.day_open
    if ctx.trendiness < p.pb_min_trendiness or abs(move) < p.pb_min_move_atr * ctx.atr15:
        return None
    near_ema = abs(ctx.spot - ctx.ema21_15) <= 0.6 * ctx.atr15
    if move > 0:
        ok = (
            near_ema
            and ctx.ema9_15 > ctx.ema21_15
            and ctx.last5_close > ctx.last5_open
            and ctx.h1_trend >= 0
        )
        if not ok:
            return None
        stop, target = _directional_levels(ctx, BULL, ctx.ema21_15 - 0.5 * ctx.atr15, p)
        direction = BULL
    else:
        ok = (
            near_ema
            and ctx.ema9_15 < ctx.ema21_15
            and ctx.last5_close < ctx.last5_open
            and ctx.h1_trend <= 0
        )
        if not ok:
            return None
        stop, target = _directional_levels(ctx, BEAR, ctx.ema21_15 + 0.5 * ctx.atr15, p)
        direction = BEAR
    return TradeIntent(
        strategy="TREND_PULLBACK",
        underlying=ctx.symbol,
        direction=direction,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=stop if direction == BULL else None,
        stop_high=stop if direction == BEAR else None,
        target=target,
        width_steps=p.trend_width_steps,
        reason=f"Trend day (trendiness {ctx.trendiness:.2f}) pullback to EMA21 resuming",
    )


def _range_fade(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    m = ctx.minutes_since_open
    if not (p.fade_first_entry_min <= m <= p.fade_last_entry_min):
        return None
    if ctx.vol_ratio > p.range_vol_ratio_max or ctx.trendiness > p.fade_max_trendiness:
        return None
    if not _iv_ok_for_range(ctx, p):
        return None
    stretch = (ctx.spot - ctx.twap) / ctx.atr15 if ctx.atr15 > 0 else 0.0
    if (
        stretch >= p.fade_stretch_atr
        and ctx.rsi5 >= p.fade_rsi_hi
        and ctx.last5_close < ctx.last5_open
    ):
        direction = BEAR
        structural = ctx.sess_high + 0.3 * ctx.atr15
    elif (
        stretch <= -p.fade_stretch_atr
        and ctx.rsi5 <= p.fade_rsi_lo
        and ctx.last5_close > ctx.last5_open
    ):
        direction = BULL
        structural = ctx.sess_low - 0.3 * ctx.atr15
    else:
        return None
    floor = p.min_stop_atr * ctx.atr15
    if direction == BULL:
        stop = min(structural, ctx.spot - floor)
    else:
        stop = max(structural, ctx.spot + floor)
    return TradeIntent(
        strategy="RANGE_FADE",
        underlying=ctx.symbol,
        direction=direction,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=stop if direction == BULL else None,
        stop_high=stop if direction == BEAR else None,
        target=ctx.twap,  # mean reversion target, not 2R
        width_steps=p.fade_width_steps,
        reason=f"Range day stretch {stretch:+.1f} ATR from TWAP, RSI5 {ctx.rsi5:.0f}, reversal bar",
    )


def _range_condor(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    m = ctx.minutes_since_open
    if not (p.condor_first_entry_min <= m <= p.condor_last_entry_min):
        return None
    if ctx.dte is None or ctx.dte > p.condor_max_dte:
        return None
    if ctx.vol_ratio > p.range_vol_ratio_max or ctx.trendiness > p.condor_max_trendiness:
        return None
    if not _iv_ok_for_range(ctx, p):
        return None
    if ctx.atr15 <= 0 or ctx.day_range > p.condor_max_range_atr * ctx.atr15:
        return None
    step = ctx.strike_step
    buf = p.condor_buffer_atr * ctx.atr15
    call_k = ctx.sess_high + buf
    put_k = ctx.sess_low - buf
    if ctx.call_wall is not None and ctx.call_wall > ctx.spot:
        call_k = max(call_k, ctx.call_wall)
    if ctx.put_wall is not None and ctx.put_wall < ctx.spot:
        put_k = min(put_k, ctx.put_wall)
    import math

    call_k = math.ceil(call_k / step) * step
    put_k = math.floor(put_k / step) * step
    return TradeIntent(
        strategy="RANGE_CONDOR",
        underlying=ctx.symbol,
        direction=NEUTRAL,
        structure="iron_condor",
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=put_k,
        stop_high=call_k,
        width_steps=p.condor_wing_steps,
        short_call=call_k,
        short_put=put_k,
        premium_target_pct=p.condor_take_pct,
        premium_stop_mult=p.condor_stop_mult,
        reason=(
            f"Quiet range day (trendiness {ctx.trendiness:.2f}, vol ratio {ctx.vol_ratio:.2f}); "
            f"shorts {put_k:.0f}/{call_k:.0f} outside range + OI walls, DTE {ctx.dte}"
        ),
    )


def _sc_call_condition(ctx: MarketContext, when: str) -> bool:
    """Research gate for SWING_CREDIT's conditional call side (PlaybookParams.sc_call_when)."""
    if when == "range":
        return ctx.regime == "RANGE"
    if when == "below_dma":
        return ctx.d_trend < 0 and ctx.sma50 is not None and ctx.spot < ctx.sma50
    if when == "rally":
        return (
            ctx.d_trend > 0
            and ctx.d_low5 is not None
            and ctx.d_atr > 0
            and ctx.spot - ctx.d_low5 >= 3.0 * ctx.d_atr
        )
    raise ValueError(f"unknown sc_call_when {when!r}")


def _swing_credit(
    ctx: MarketContext, p: PlaybookParams, name: str = "SWING_CREDIT"
) -> TradeIntent | None:
    """Sell defined-risk premium near the close and hold for overnight theta.

    Regime-aware side selection: daily uptrend -> bull put spread, downtrend -> bear call
    spread, no daily trend -> iron condor. Shorts sit outside the IV-implied move to expiry.
    """
    import math

    if ctx.minutes_since_open < p.sc_entry_min or ctx.dte is None or ctx.atm_iv is None:
        return None
    if not (p.sc_min_dte <= ctx.dte <= p.sc_max_dte) or ctx.dte in p.sc_skip_dtes:
        return None
    if p.sc_min_iv is not None and ctx.atm_iv < p.sc_min_iv:
        return None
    em = ctx.spot * ctx.atm_iv / 100.0 * math.sqrt(ctx.dte / 365.0)
    step = ctx.strike_step
    call_k = math.ceil((ctx.spot + p.sc_em_mult * em) / step) * step
    put_k = math.floor((ctx.spot - p.sc_em_mult * em) / step) * step
    if not _vrp_ok(ctx, ctx.atm_iv, p):
        return None
    trend = ctx.d_trend
    extra_call = p.sc_call_when is not None and _sc_call_condition(ctx, p.sc_call_when)
    if trend < 0 and not p.sc_bear_side and not extra_call:
        return None
    short_call = call_k if (trend <= 0 or extra_call) else None
    short_put = put_k if trend >= 0 else None
    if short_call is not None and short_put is not None:
        direction, structure = NEUTRAL, "iron_condor"
    else:
        direction, structure = (BULL if short_put is not None else BEAR), "credit_spread"
    return TradeIntent(
        strategy=name,
        underlying=ctx.symbol,
        direction=direction,
        structure=structure,
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=short_put,
        stop_high=short_call,
        width_steps=p.sc_wing_steps,
        short_call=short_call,
        short_put=short_put,
        premium_target_pct=p.sc_take_pct,
        premium_stop_mult=p.sc_stop_mult,
        holding="swing",
        exit_days_before_expiry=p.sc_exit_days_before_expiry,
        max_hold_days=10,
        reason=(
            f"Positional {structure} (d_trend {ctx.d_trend:+d}), IV {ctx.atm_iv:.1f}, DTE "
            f"{ctx.dte}, shorts outside {p.sc_em_mult:.1f}x expected move {em:.0f}"
        ),
    )


def _swing_credit_l2(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    return _swing_credit(ctx, p, "SWING_CREDIT_L2")


def _swing_credit_l3(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    return _swing_credit(ctx, p, "SWING_CREDIT_L3")


def ladder_blocked(strategy: str, symbol: str, memory: DayMemory) -> bool:
    """A SWING_CREDIT ladder rung may not open if any SWING_CREDIT-family entry was already
    made on ``symbol`` today. Only the rungs are checked, so SWING_CREDIT alone is unchanged."""
    if strategy not in SC_LADDER_BOOKS:
        return False
    return any(memory.fired.get((symbol, s), 0) for s in SC_FAMILY)


def _far_strangle(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    """Naked far-OTM strangle on the nearest weekly, fs_sessions sessions before expiry."""
    import math

    from ai_automator.market_calendar import nse_calendar

    if ctx.symbol not in p.fs_symbols or ctx.minutes_since_open < p.sc_entry_min:
        return None
    if ctx.expiry is None or ctx.dte is None or ctx.dte <= 0 or not ctx.atm_iv:
        return None
    if p.fs_min_iv is not None and ctx.atm_iv < p.fs_min_iv:
        return None
    sessions_left = ctx.sessions_to_expiry
    if sessions_left is None:
        today = ctx.now.date()
        sessions_left = nse_calendar().sessions_in(
            today + timedelta(days=1), ctx.expiry + timedelta(days=1)
        )
    if sessions_left != p.fs_sessions:
        return None
    em = ctx.spot * ctx.atm_iv / 100.0 * math.sqrt(ctx.dte / 365.0)
    step = ctx.strike_step
    call_k = math.ceil((ctx.spot + p.fs_em_mult * em) / step) * step
    put_k = math.floor((ctx.spot - p.fs_em_mult * em) / step) * step
    return TradeIntent(
        strategy="FAR_STRANGLE",
        underlying=ctx.symbol,
        direction=NEUTRAL,
        structure="short_strangle",
        spot=ctx.spot,
        atr=ctx.d_atr,
        short_call=call_k,
        short_put=put_k,
        premium_stop_mult=p.fs_stop_mult,
        holding="swing",
        exit_days_before_expiry=0,
        max_hold_days=10,
        lots_cap=p.fs_max_lots,
        reason=(
            f"NAKED far-OTM strangle, IV {ctx.atm_iv:.1f}, {sessions_left} sessions to expiry, "
            f"shorts {p.fs_em_mult:.1f}x expected move ({em:.0f}) out, stop at "
            f"{p.fs_stop_mult:g}x credit loss"
        ),
    )


def _vrp_ok(ctx: MarketContext, iv: float | None, p: PlaybookParams) -> bool:
    if p.vrp_min_ratio is None or iv is None or not ctx.hv20:
        return True
    return iv >= p.vrp_min_ratio * ctx.hv20


def _swing_trend_lb(ctx: MarketContext, p: PlaybookParams, name: str) -> TradeIntent | None:
    """Daily breakout of the prior N-session range, held a few days as a debit spread."""
    lookback = TREND_LOOKBACKS[name]
    if ctx.minutes_since_open < p.st_entry_min or ctx.dte is None:
        return None
    if p.st_expiry_min_dte <= 0 and ctx.dte < p.st_min_dte:
        return None
    hi = {20: ctx.d_high20, 10: ctx.d_high10, 55: ctx.d_high55}[lookback]
    lo = {20: ctx.d_low20, 10: ctx.d_low10, 55: ctx.d_low55}[lookback]
    if hi is None or lo is None or ctx.d_atr <= 0:
        return None
    if p.st_min_iv is not None and ctx.atm_iv is not None and ctx.atm_iv < p.st_min_iv:
        return None
    if p.st_min_vol_ratio is not None and ctx.vol_ratio < p.st_min_vol_ratio:
        return None
    brk = p.st_min_break_datr * ctx.d_atr
    min_dt = 1 if p.st_strict_d_trend else 0
    gate = p.st_regime_gate
    if ctx.spot > hi + brk and ctx.d_trend >= min_dt and ctx.h1_trend > 0:
        if gate and ctx.regime != "TREND_UP":
            return None
        direction = BULL
        stop = ctx.spot - p.st_stop_datr * ctx.d_atr
        target = None if p.st_target_r is None else ctx.spot + p.st_target_r * (ctx.spot - stop)
    elif not p.st_long_only and ctx.spot < lo - brk and ctx.d_trend <= -min_dt and ctx.h1_trend < 0:
        if gate and ctx.regime != "TREND_DOWN":
            return None
        direction = BEAR
        stop = ctx.spot + p.st_stop_datr * ctx.d_atr
        target = None if p.st_target_r is None else ctx.spot - p.st_target_r * (stop - ctx.spot)
    else:
        return None
    return TradeIntent(
        strategy=name,
        underlying=ctx.symbol,
        direction=direction,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.d_atr,
        stop_low=stop if direction == BULL else None,
        stop_high=stop if direction == BEAR else None,
        target=target,
        width_steps=p.st_width_steps,
        size_scale=p.st_ensemble_scale if len(_enabled_trend(p)) > 1 else 1.0,
        holding="swing",
        exit_days_before_expiry=1,
        stop_on_close_only=True,
        max_hold_days=p.st_max_hold_days,
        trail_atr=None if p.st_trail_datr is None else p.st_trail_datr * ctx.d_atr,
        min_expiry_dte=p.st_expiry_min_dte,
        reason=f"Daily {lookback}-session {'high' if direction == BULL else 'low'} breakout, "
        f"d_ATR {ctx.d_atr:.0f}",
    )


def _enabled_trend(p: PlaybookParams) -> list[str]:
    return [n for n in p.enabled if n in TREND_LOOKBACKS]


def _swing_trend(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    return _swing_trend_lb(ctx, p, "SWING_TREND")


def _swing_trend_10(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    return _swing_trend_lb(ctx, p, "SWING_TREND_10")


def _swing_trend_55(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    return _swing_trend_lb(ctx, p, "SWING_TREND_55")


def _regime_credit(
    name: str,
    ctx: MarketContext,
    p: PlaybookParams,
    direction: PositionDirection,
    dte_window: tuple[int, int],
    em_mult: float,
    exit_days_before_expiry: int,
    why: str,
    vrp_gate: bool = False,
) -> TradeIntent | None:
    """Shared builder: defined-risk credit spread / condor ~em_mult expected moves out."""
    import math

    if ctx.minutes_since_open < p.sc_entry_min or ctx.atm_iv is None or ctx.atm_iv <= 0:
        return None
    exp = ctx.expiry_with_dte(*dte_window)
    if exp is None:
        return None
    dte = (exp - ctx.now.date()).days
    iv = ctx.atm_iv
    if p.rp_term_iv:
        iv = ctx.iv_for(exp) or ctx.atm_iv
    if vrp_gate and not _vrp_ok(ctx, iv, p):
        return None
    em = ctx.spot * iv / 100.0 * math.sqrt(dte / 365.0)
    step = ctx.strike_step
    wing = max(4, round(p.rp_wing_em * em / step))
    short_call = math.ceil((ctx.spot + em_mult * em) / step) * step if direction != BULL else None
    short_put = math.floor((ctx.spot - em_mult * em) / step) * step if direction != BEAR else None
    structure = "iron_condor" if direction == NEUTRAL else "credit_spread"
    return TradeIntent(
        strategy=name,
        underlying=ctx.symbol,
        direction=direction,
        structure=structure,
        spot=ctx.spot,
        atr=ctx.d_atr,
        stop_low=short_put,
        stop_high=short_call,
        width_steps=wing,
        short_call=short_call,
        short_put=short_put,
        premium_target_pct=p.rp_take_pct,
        premium_stop_mult=p.rp_stop_mult,
        holding="swing",
        exit_days_before_expiry=exit_days_before_expiry,
        max_hold_days=p.rp_max_hold_days,
        min_expiry_dte=dte,
        reason=f"{why}; regime {ctx.regime}, IV {iv:.1f}, DTE {dte}, "
        f"shorts {em_mult:.1f}x EM ({em:.0f}) out",
    )


def _monthly_condor(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    if ctx.regime != "RANGE":
        return None
    return _regime_credit(
        "MONTHLY_CONDOR",
        ctx,
        p,
        NEUTRAL,
        p.mc_dte,
        p.mc_em_mult,
        p.mc_exit_days_before_expiry,
        "Range regime: monthly iron condor",
        vrp_gate=True,
    )


def _panic_put(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    if ctx.regime != "HIGH_VOL" or ctx.sma50 is None or ctx.spot >= ctx.sma50:
        return None
    if ctx.spot <= ctx.day_open:  # wait for a green close: the selling has paused
        return None
    return _regime_credit(
        "PANIC_PUT",
        ctx,
        p,
        BULL,
        p.pp_dte,
        p.pp_em_mult,
        2,
        "High-vol selloff pausing: sell put spread into the fear",
    )


def _monthly_put(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    if ctx.regime != "TREND_UP":
        return None
    return _regime_credit(
        "MONTHLY_PUT",
        ctx,
        p,
        BULL,
        p.tp_dte,
        p.tp_em_mult,
        p.mc_exit_days_before_expiry,
        "Uptrend regime: monthly put spread below the market",
        vrp_gate=True,
    )


def _crash_put(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    """Fast selloff extending: high-vol regime, below SMA50, fresh 20-session low, red day."""
    if ctx.minutes_since_open < p.st_entry_min or ctx.dte is None or ctx.d_atr <= 0:
        return None
    if ctx.regime != "HIGH_VOL" or ctx.sma50 is None or ctx.d_low20 is None:
        return None
    if not (ctx.spot < ctx.sma50 and ctx.spot < ctx.d_low20 and ctx.spot < ctx.day_open):
        return None
    stop = ctx.spot + p.cp_stop_datr * ctx.d_atr
    return TradeIntent(
        strategy="CRASH_PUT",
        underlying=ctx.symbol,
        direction=BEAR,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.d_atr,
        stop_high=stop,
        target=ctx.spot - p.cp_target_r * (stop - ctx.spot),
        width_steps=p.st_width_steps,
        holding="swing",
        exit_days_before_expiry=1,
        stop_on_close_only=True,
        max_hold_days=p.cp_max_hold_days,
        min_expiry_dte=p.st_expiry_min_dte,
        reason=f"High-vol selloff making a fresh 20d low on a red day, d_ATR {ctx.d_atr:.0f}",
    )


def _bear_call(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    if ctx.regime != "TREND_DOWN" or ctx.spot >= ctx.day_open:
        return None
    return _regime_credit(
        "BEAR_CALL",
        ctx,
        p,
        BEAR,
        p.bc_dte,
        p.bc_em_mult,
        2,
        "Downtrend resuming: call spread above the market",
    )


def _gap_fade(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    """Opening gap that fails inside the first hour: fade back toward the previous close."""
    m = ctx.minutes_since_open
    if not (p.gf_first_entry_min <= m <= p.gf_last_entry_min) or ctx.prev_close is None:
        return None
    min_gap = p.gf_min_gap_pct_index if ctx.is_index else p.gf_min_gap_pct_stock
    if abs(ctx.gap_pct) < min_gap or ctx.atr15 <= 0:
        return None
    floor = p.min_stop_atr * ctx.atr15
    if ctx.gap_pct > 0 and ctx.spot < ctx.day_open and ctx.spot < ctx.twap:
        direction = BEAR
        stop = max(ctx.sess_high + 0.2 * ctx.atr15, ctx.spot + floor)
        target = max(ctx.prev_close, ctx.spot - p.target_r * (stop - ctx.spot))
        if target >= ctx.spot:
            return None
    elif ctx.gap_pct < 0 and ctx.spot > ctx.day_open and ctx.spot > ctx.twap:
        direction = BULL
        stop = min(ctx.sess_low - 0.2 * ctx.atr15, ctx.spot - floor)
        target = min(ctx.prev_close, ctx.spot + p.target_r * (ctx.spot - stop))
        if target <= ctx.spot:
            return None
    else:
        return None
    return TradeIntent(
        strategy="GAP_FADE",
        underlying=ctx.symbol,
        direction=direction,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=stop if direction == BULL else None,
        stop_high=stop if direction == BEAR else None,
        target=target,
        width_steps=p.gf_width_steps,
        reason=f"Gap {ctx.gap_pct:+.2f}% failing back through the open and TWAP",
    )


def _swing_reversion(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    """Buy-the-dip / sell-the-rip inside a daily trend, expressed as a credit spread."""
    import math

    if ctx.minutes_since_open < p.sr_entry_min or ctx.dte is None or ctx.atm_iv is None:
        return None
    if not (p.sr_min_dte <= ctx.dte <= p.sr_max_dte):
        return None
    if ctx.d_low5 is None or ctx.d_high5 is None:
        return None
    em = ctx.spot * ctx.atm_iv / 100.0 * math.sqrt(ctx.dte / 365.0)
    step = ctx.strike_step
    if ctx.d_trend > 0 and ctx.spot <= ctx.d_low5:
        direction, short_put, short_call = (
            BULL,
            (math.floor((ctx.spot - p.sr_em_mult * em) / step) * step),
            None,
        )
    elif ctx.d_trend < 0 and ctx.spot >= ctx.d_high5:
        direction, short_put, short_call = (
            BEAR,
            None,
            (math.ceil((ctx.spot + p.sr_em_mult * em) / step) * step),
        )
    else:
        return None
    return TradeIntent(
        strategy="SWING_REVERSION",
        underlying=ctx.symbol,
        direction=direction,
        structure="credit_spread",
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=short_put,
        stop_high=short_call,
        width_steps=p.sr_wing_steps,
        short_call=short_call,
        short_put=short_put,
        premium_target_pct=p.sr_take_pct,
        premium_stop_mult=p.sr_stop_mult,
        holding="swing",
        exit_days_before_expiry=0,
        max_hold_days=5,
        reason=(
            f"Daily {'up' if direction == BULL else 'down'}trend pulled back to a 5-session "
            f"{'low' if direction == BULL else 'high'}; credit spread "
            f"{p.sr_em_mult:.1f}x EM away, DTE {ctx.dte}"
        ),
    )


def _rs_momentum(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    """Single-stock relative strength/weakness vs NIFTY confirmed by its own ORB + TWAP."""
    if ctx.is_index or ctx.rs_vs_index is None or ctx.orb_high is None:
        return None
    m = ctx.minutes_since_open
    if not (p.rs_first_entry_min <= m <= p.rs_last_entry_min):
        return None
    if (
        ctx.rs_vs_index >= p.rs_min_pct
        and ctx.spot > ctx.orb_high
        and ctx.spot > ctx.twap
        and ctx.ema9_15 > ctx.ema21_15
        and ctx.h1_trend >= 0
    ):
        direction = BULL
        structural = min(ctx.twap, ctx.orb_low)
    elif (
        ctx.rs_vs_index <= -p.rs_min_pct
        and ctx.spot < ctx.orb_low
        and ctx.spot < ctx.twap
        and ctx.ema9_15 < ctx.ema21_15
        and ctx.h1_trend <= 0
    ):
        direction = BEAR
        structural = max(ctx.twap, ctx.orb_high)
    else:
        return None
    stop, target = _directional_levels(ctx, direction, structural, p)
    return TradeIntent(
        strategy="RS_MOMENTUM",
        underlying=ctx.symbol,
        direction=direction,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.atr15,
        stop_low=stop if direction == BULL else None,
        stop_high=stop if direction == BEAR else None,
        target=target,
        width_steps=p.trend_width_steps,
        reason=f"Relative strength {ctx.rs_vs_index:+.2f}% vs NIFTY with ORB/TWAP/EMA confirmation",
    )


def _monthlies(ctx: MarketContext) -> tuple:
    """Monthly expiries: the last listed expiry of each calendar month."""
    last: dict[tuple[int, int], object] = {}
    for e in ctx.expiries:
        last[(e.year, e.month)] = e
    return tuple(sorted(last.values()))


def _first_with_dte(ctx: MarketContext, exps, lo: int, hi: int):
    today = ctx.now.date()
    return next((e for e in exps if lo <= (e - today).days <= hi), None)


def _managed_condor(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    lo, hi = p.mg_dte
    if p.mg_monthly_only:
        exp = _first_with_dte(ctx, _monthlies(ctx), lo, hi)
        if exp is None:
            return None
        lo = hi = (exp - ctx.now.date()).days
    it = _regime_credit(
        "MANAGED_CONDOR",
        ctx,
        replace(p, rp_term_iv=True),  # strikes off the traded expiry's IV, not the front week
        BULL if p.mg_put_only else NEUTRAL,
        (lo, hi),
        p.mg_em_mult,
        p.mg_exit_dte,
        "Managed 45-DTE " + ("put spread" if p.mg_put_only else "iron condor"),
    )
    if it is None:
        return None
    return replace(
        it,
        premium_target_pct=p.mg_take_pct,
        premium_stop_mult=p.mg_stop_mult,
        stop_low=it.stop_low if p.mg_spot_stop else None,
        stop_high=it.stop_high if p.mg_spot_stop else None,
        max_hold_days=60,
    )


def _calendar(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    import math

    if ctx.minutes_since_open < p.sc_entry_min or not ctx.atm_iv:
        return None
    today = ctx.now.date()
    exps = _monthlies(ctx) if p.cal_monthly_only else ctx.expiries
    short = _first_with_dte(ctx, exps, *p.cal_short_dte)
    if short is None:
        return None
    far = next((e for e in exps if (e - short).days >= p.cal_gap_days), None)
    if far is None:
        return None
    iv = ctx.iv_for(short) or ctx.atm_iv
    if (p.cal_min_iv is not None and iv < p.cal_min_iv) or (
        p.cal_max_iv is not None and iv > p.cal_max_iv
    ):
        return None
    sdte = (short - today).days
    step = ctx.strike_step
    k = round(ctx.spot / step) * step
    call = k >= ctx.spot  # the out-of-the-money side of the ATM strike (tighter quotes)
    em = ctx.spot * iv / 100.0 * math.sqrt(sdte / 365.0)
    band = p.cal_stop_em * em if p.cal_stop_em is not None else None
    return TradeIntent(
        strategy="CALENDAR",
        underlying=ctx.symbol,
        direction=NEUTRAL,
        structure="calendar",
        spot=ctx.spot,
        atr=ctx.d_atr,
        stop_low=k - band if band is not None else None,
        stop_high=k + band if band is not None else None,
        short_call=k if call else None,
        short_put=None if call else k,
        debit_take_pct=p.cal_take_pct,
        debit_stop_pct=p.cal_stop_pct,
        holding="swing",
        exit_days_before_expiry=p.cal_exit_dte,
        max_hold_days=p.cal_max_hold_days,
        min_expiry_dte=sdte,
        long_expiry_dte=(far - today).days,
        reason=f"ATM {'call' if call else 'put'} calendar {k:.0f}: sell {short}, buy {far}; "
        f"IV {iv:.1f}, EM {em:.0f}",
    )


STRATEGIES = {
    "TREND_ORB": _trend_orb,
    "TREND_PULLBACK": _trend_pullback,
    "RANGE_FADE": _range_fade,
    "RANGE_CONDOR": _range_condor,
    "SWING_CREDIT": _swing_credit,
    "SWING_CREDIT_L2": _swing_credit_l2,
    "SWING_CREDIT_L3": _swing_credit_l3,
    "SWING_TREND": _swing_trend,
    "SWING_TREND_10": _swing_trend_10,
    "SWING_TREND_55": _swing_trend_55,
    "MONTHLY_CONDOR": _monthly_condor,
    "PANIC_PUT": _panic_put,
    "BEAR_CALL": _bear_call,
    "MONTHLY_PUT": _monthly_put,
    "CRASH_PUT": _crash_put,
    "GAP_FADE": _gap_fade,
    "SWING_REVERSION": _swing_reversion,
    "RS_MOMENTUM": _rs_momentum,
    "MANAGED_CONDOR": _managed_condor,
    "CALENDAR": _calendar,
    "FAR_STRANGLE": _far_strangle,
}

INTRADAY = {
    "TREND_ORB",
    "TREND_PULLBACK",
    "RANGE_FADE",
    "RANGE_CONDOR",
    "GAP_FADE",
    "RS_MOMENTUM",
}

# Contrarian by design: buying into a downtrend (or selling into an uptrend) is the thesis,
# so checklist C2 ("fighting both the daily and hourly trend") does not apply to them.
CONTRARIAN = {"PANIC_PUT"}

ONE_SHOT_PER_DAY = {
    "RANGE_CONDOR",
    "SWING_CREDIT",
    "SWING_CREDIT_L2",
    "SWING_CREDIT_L3",
    "SWING_TREND",
    "SWING_TREND_10",
    "SWING_TREND_55",
    "SWING_REVERSION",
    "GAP_FADE",
    "MONTHLY_CONDOR",
    "PANIC_PUT",
    "BEAR_CALL",
    "MONTHLY_PUT",
    "CRASH_PUT",
    "MANAGED_CONDOR",
    "CALENDAR",
    "FAR_STRANGLE",
}


def checklist_violations(
    intent: TradeIntent,
    ctx: MarketContext,
    memory: DayMemory,
    events: list[EventWindow] | None,
    p: PlaybookParams,
) -> list[str]:
    """The Devil's Advocate's four fatal-trap VETO conditions, as deterministic rules."""
    out: list[str] = []
    # C1 imminent HIGH event (macro or this symbol) within the block window either side
    for ev in events or []:
        if ev.severity.upper() != "HIGH":
            continue
        if ev.scope not in {"MACRO", ctx.symbol}:
            continue
        if abs(ev.when - ctx.now) <= timedelta(minutes=p.event_block_minutes):
            out.append(f"C1 HIGH event within {p.event_block_minutes}m")
    # C1b positional premium would be carried into a HIGH event (gap risk on short options)
    if p.premium_event_block_days > 0 and intent.holding == "swing" and intent.book == "premium":
        for ev in events or []:
            if ev.severity.upper() != "HIGH" or ev.scope not in {"MACRO", ctx.symbol}:
                continue
            ahead = (ev.when.date() - ctx.now.date()).days
            if ev.when > ctx.now and ahead <= p.premium_event_block_days:
                out.append(f"C1b HIGH event in {ahead}d while holding short premium")
                break
    # C2 directional trade fighting BOTH daily and hourly trend
    contrarian = p.c2_exempt_contrarian and intent.strategy in CONTRARIAN
    if not contrarian and intent.direction == BULL and ctx.d_trend < 0 and ctx.h1_trend < 0:
        out.append("C2 long against both 1d and 1h downtrend")
    if not contrarian and intent.direction == BEAR and ctx.d_trend > 0 and ctx.h1_trend > 0:
        out.append("C2 short against both 1d and 1h uptrend")
    # C3 OI wall leaves < wall_room_r of room (trend trades only; fades target TWAP)
    if intent.strategy in OI_WALL_CHECKED:
        if intent.direction == BULL and intent.stop_low is not None and ctx.call_wall:
            risk = ctx.spot - intent.stop_low
            if 0 < ctx.call_wall - ctx.spot < p.wall_room_r * risk:
                out.append(f"C3 call wall {ctx.call_wall:.0f} inside {p.wall_room_r}R")
        if intent.direction == BEAR and intent.stop_high is not None and ctx.put_wall:
            risk = intent.stop_high - ctx.spot
            if 0 < ctx.spot - ctx.put_wall < p.wall_room_r * risk:
                out.append(f"C3 put wall {ctx.put_wall:.0f} inside {p.wall_room_r}R")
    # C4 same setup already failed today
    if (ctx.symbol, intent.strategy, intent.direction.value) in memory.stopped:
        out.append("C4 same setup already stopped out today")
    return out


def generate_intents(
    ctx: MarketContext,
    memory: DayMemory,
    p: PlaybookParams,
    events: list[EventWindow] | None = None,
) -> list[tuple[TradeIntent, list[str]]]:
    """Run every enabled strategy; return (intent, checklist_violations) in priority order."""
    out: list[tuple[TradeIntent, list[str]]] = []
    for name in p.enabled:
        fn = STRATEGIES[name]
        if (
            p.intraday_symbols is not None
            and name in INTRADAY
            and ctx.symbol not in p.intraday_symbols
        ):
            continue
        if name in ONE_SHOT_PER_DAY and memory.fired.get((ctx.symbol, name), 0) >= 1:
            continue
        intent = fn(ctx, p)
        if intent is None:
            continue
        if name in INTRADAY and p.intraday_min_dte > intent.min_expiry_dte:
            intent = replace(intent, min_expiry_dte=p.intraday_min_dte)
        scale = dict(p.size_scales).get(name)
        if scale is not None:
            intent = replace(intent, size_scale=intent.size_scale * scale)
        violations = checklist_violations(intent, ctx, memory, events, p) if p.checklist else []
        out.append((intent, violations))
    return out
