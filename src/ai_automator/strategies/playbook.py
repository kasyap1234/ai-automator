"""Deterministic positional options playbook + coded Devil's-Advocate checklist.

Strategies (the live set is ``runtime.rules_strategies``; the rest are shadow books):
- ``SWING_CREDIT``    2-5 DTE credit spread / condor outside the expected move (live)
- ``SWING_TREND``     20-session breakout -> debit spread held up to 10 sessions
- ``MONTHLY_CONDOR``  range regime -> monthly iron condor
- ``PANIC_PUT``       high-vol selloff pausing -> bull put spread
- ``MONTHLY_PUT``     uptrend regime -> monthly bull put spread
- ``FAR_STRANGLE``    naked far-OTM weekly strangle

Rejected strategies (intraday ORB/pullback/fade/condor, GAP_FADE, RS_MOMENTUM, SWING_REVERSION,
BEAR_CALL, CRASH_PUT, MANAGED_CONDOR, CALENDAR, the SWING_CREDIT ladder and the 10/55-session
breakouts) were removed on 2026-12-22; docs/strategy-review-*.md has the evidence and commit
3915077 the code.

The checklist replaces the LLM critic's VETO conditions with exact rules:
 C1 imminent HIGH-severity event, C2 directional trade fighting BOTH 1d and 1h trend,
 C4 same setup already stopped out today. (C3, OI wall room, applied to removed strategies.)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Literal

from ai_automator.execution_models import PositionDirection
from ai_automator.strategies.features import MarketContext

Structure = Literal["debit_spread", "credit_spread", "iron_condor", "buy_option", "short_strangle"]

BULL = PositionDirection.BULLISH
BEAR = PositionDirection.BEARISH
NEUTRAL = PositionDirection.NEUTRAL


# one position slot per underlying and book, so strategies in different books can be open together
BOOKS = {
    "SWING_CREDIT": "premium",
    "SWING_TREND": "directional",
    "MONTHLY_CONDOR": "premium_m",
    "PANIC_PUT": "premium_v",
    "MONTHLY_PUT": "premium_t",
    # Naked far-OTM weekly strangle (docs/strategy-review-round3-2026-12-05.md): undefined risk,
    # so the risk gate accepts it only when it is listed in risk.naked_strategies, sizes it on
    # its premium stop and caps it at fs_max_lots.
    "FAR_STRANGLE": "naked",
}


def book_of(strategy: str) -> str:
    """Position slot per underlying. Unknown names (old intraday advisories) are "intraday"."""
    return BOOKS.get(strategy, "intraday")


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
    # short_strangle: undefined-risk; the plan carries the stop-based risk and this lot cap
    lots_cap: int = 50

    @property
    def book(self) -> str:
        return book_of(self.strategy)


@dataclass(frozen=True)
class PlaybookParams:
    enabled: tuple[str, ...] = (
        "SWING_CREDIT",
        "SWING_TREND",
        "MONTHLY_CONDOR",
        "PANIC_PUT",
    )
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
    # inverse weekly-P&L volatility measured on 2010-2019 only (then confirmed on 2020-2026).
    size_scales: tuple[tuple[str, float], ...] = (
        ("SWING_CREDIT", 0.98),
        ("SWING_TREND", 0.25),
        ("MONTHLY_CONDOR", 0.52),
        ("PANIC_PUT", 1.0),
        ("MONTHLY_PUT", 0.52),
        ("FAR_STRANGLE", 1.0),  # sized on the stop loss, capped at fs_max_lots
    )
    # checklist
    event_block_minutes: int = 60
    # Skip C2 for CONTRARIAN strategies. Off: it helped on 2010-19 but failed the 2020-26
    # confirmation - C2 is what stopped PANIC_PUT selling puts into the March 2020 crash.
    c2_exempt_contrarian: bool = False
    premium_event_block_days: int = 0  # >0: no new positional credit within N days of a HIGH event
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


def _swing_credit(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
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
        strategy="SWING_CREDIT",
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


def _swing_trend(ctx: MarketContext, p: PlaybookParams) -> TradeIntent | None:
    """Daily breakout of the prior 20-session range, held a few days as a debit spread."""
    if ctx.minutes_since_open < p.st_entry_min or ctx.dte is None:
        return None
    if p.st_expiry_min_dte <= 0 and ctx.dte < p.st_min_dte:
        return None
    hi, lo = ctx.d_high20, ctx.d_low20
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
        strategy="SWING_TREND",
        underlying=ctx.symbol,
        direction=direction,
        structure="debit_spread",
        spot=ctx.spot,
        atr=ctx.d_atr,
        stop_low=stop if direction == BULL else None,
        stop_high=stop if direction == BEAR else None,
        target=target,
        width_steps=p.st_width_steps,
        holding="swing",
        exit_days_before_expiry=1,
        stop_on_close_only=True,
        max_hold_days=p.st_max_hold_days,
        trail_atr=None if p.st_trail_datr is None else p.st_trail_datr * ctx.d_atr,
        min_expiry_dte=p.st_expiry_min_dte,
        reason=f"Daily 20-session {'high' if direction == BULL else 'low'} breakout, "
        f"d_ATR {ctx.d_atr:.0f}",
    )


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


STRATEGIES = {
    "SWING_CREDIT": _swing_credit,
    "SWING_TREND": _swing_trend,
    "MONTHLY_CONDOR": _monthly_condor,
    "PANIC_PUT": _panic_put,
    "MONTHLY_PUT": _monthly_put,
    "FAR_STRANGLE": _far_strangle,
}

# Contrarian by design: buying into a downtrend (or selling into an uptrend) is the thesis,
# so checklist C2 ("fighting both the daily and hourly trend") does not apply to them.
CONTRARIAN = {"PANIC_PUT"}


def checklist_violations(
    intent: TradeIntent,
    ctx: MarketContext,
    memory: DayMemory,
    events: list[EventWindow] | None,
    p: PlaybookParams,
) -> list[str]:
    """The Devil's Advocate's fatal-trap VETO conditions, as deterministic rules."""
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
        # every strategy is one entry per symbol per day
        if memory.fired.get((ctx.symbol, name), 0) >= 1:
            continue
        intent = fn(ctx, p)
        if intent is None:
            continue
        scale = dict(p.size_scales).get(name)
        if scale is not None:
            intent = replace(intent, size_scale=intent.size_scale * scale)
        violations = checklist_violations(intent, ctx, memory, events, p) if p.checklist else []
        out.append((intent, violations))
    return out
