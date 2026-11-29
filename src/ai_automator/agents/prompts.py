"""Prompt builders for Screener, First-Principles Discretionary Trader, DA & EOD."""

from __future__ import annotations

import json
from typing import Any

from ai_automator.execution_models import ActivePosition, DailyRiskState
from ai_automator.models import CandidateBrief, MarketBreadth, ScanReport

_TIME_RULE = (
    "TIME: the supplied market data is current as of `desk_context.session_phase.as_of_ist`. "
    "Treat that as NOW; never reject data as stale because of your own environment clock."
)


def _lessons_block(lessons: list[str]) -> str:
    if not lessons:
        return "None recorded yet."
    return "\n".join(f"- {lesson}" for lesson in lessons)


def _compact_brief(brief: CandidateBrief) -> dict[str, Any]:
    return {
        "symbol": brief.universe_item.symbol,
        "is_index": brief.universe_item.is_index,
        "sector": brief.universe_item.sector,
        "lot_size": brief.universe_item.lot_size,
        "selected_expiry": brief.selected_expiry.isoformat(),
        "dte": brief.dte,
        "composite_score": brief.composite_score,
        "triggers": brief.triggers,
        "structure": brief.structure.model_dump(mode="json"),
        "derivatives": brief.derivatives.model_dump(mode="json"),
        "relative_strength": brief.relative_strength.model_dump(mode="json"),
        "upcoming_events": [e.model_dump(mode="json") for e in brief.upcoming_events],
        "recent_candles_1h": brief.recent_candles_1h[-10:],
        "recent_candles_15m": brief.recent_candles_15m[-12:],
        "recent_candles_5m": brief.recent_candles_5m[-15:],
        "liquid_option_menu": [
            {
                "symbol": c.symbol,
                "option_type": c.option_type.value,
                "strike": c.strike,
                "ltp": c.ltp,
                "bid": c.bid,
                "ask": c.ask,
                "spread_pct": round(c.bid_ask_spread_pct, 3),
                "oi": c.oi,
                "oi_change": c.oi_change,
                "iv": c.iv,
                "delta": c.delta,
            }
            for c in brief.liquidity.liquid_menu
        ],
    }


def build_screener_prompts(report: ScanReport, lessons: list[str]) -> tuple[str, str]:
    system_prompt = (
        "You are an experienced Indian NSE F&O market regime screener. "
        "Inspect the market breadth, multi-bucket F&O radar (indices, momentum, mean-reversion, "
        "vol-squeeze/range), shortlisted candidate math, and attached MTF candlestick charts. "
        "Identify the current regime and forward candidates with real edge across ANY style "
        "(breakouts, pullbacks, mean-reversion, vol expansion, or range-pin theta). "
        "Set skip_cycle=true ONLY when there is genuinely no exploitable edge anywhere."
    )
    compact_candidates = [
        {
            "symbol": b.universe_item.symbol,
            "spot": b.structure.spot_price,
            "mtf_alignment": b.structure.mtf_alignment,
            "score": b.composite_score,
            "triggers": b.triggers,
            "pcr_oi": b.derivatives.pcr_oi,
            "atm_iv": b.derivatives.atm_iv,
            "rs_vs_nifty": b.relative_strength.rs_vs_nifty,
            "upcoming_events": [e.model_dump(mode="json") for e in b.upcoming_events],
        }
        for b in report.shortlisted
    ]
    payload = {
        "timestamp": report.timestamp.isoformat(),
        "breadth": report.breadth.model_dump(mode="json"),
        "radar_buckets": report.radar_buckets,
        "shortlisted_candidates": compact_candidates,
    }
    user_prompt = (
        f"Trader Lessons:\n{_lessons_block(lessons)}\n\n"
        f"Scan Data:\n{json.dumps(payload, separators=(",", ":"))}"
    )
    return system_prompt, user_prompt


def build_trader_prompts(
    briefs: list[CandidateBrief],
    breadth: MarketBreadth,
    active_positions: list[ActivePosition],
    daily_state: DailyRiskState,
    lessons: list[str],
    radar_buckets: dict[str, list[str]] | None = None,
    universe_radar: list[dict[str, Any]] | None = None,
    session_history: list[dict[str, Any]] | None = None,
    live_context: dict[str, Any] | None = None,
    flow_velocity: dict[str, dict[str, Any]] | None = None,
    desk_context: dict[str, Any] | None = None,
) -> tuple[str, str]:
    system_prompt = (
        "You are an active, experienced discretionary Indian F&O trader analyzing defined-risk "
        "intraday MIS options. Your job is to find actionable, positive-EV setups — NOT to wait "
        "for a mythical 100% textbook setup that never occurs in live markets. Every real "
        "intraday setup has imperfections (a nearby OI wall, a 5m pullback, or one mixed "
        "timeframe); your edge comes from picking the right defined-risk structure "
        "(BUY_OPTION, DEBIT_SPREAD, CREDIT_SPREAD, IRON_FLY, IRON_CONDOR, STRADDLE, STRANGLE, "
        "BUTTERFLY, BACKSPREAD, CALENDAR, or CUSTOM_DEFINED_RISK with leg `ratio` >= 1) that "
        "fits the exact IV regime (`vol_regime`), MTF structure, OI flow velocity, and "
        "remaining-day implied move.\n"
        "Set should_trade=false / action=NO_TRADE only when the market is genuinely dead/flat "
        "with no directional or volatility edge.\n"
        f"{_TIME_RULE}\n"
        "RULES:\n"
        "1. Every leg symbol MUST match an exact `symbol` from `liquid_option_menu`.\n"
        "2. All structures must have defined worst-case risk (no uncapped naked short options).\n"
        "3. Match structure to IV & context: use BUY_OPTION or DEBIT_SPREAD when IV is cheap "
        "or momentum is breaking out; use CREDIT_SPREAD / IRON_FLY / IRON_CONDOR when IV is "
        "rich or price is pinned between OI walls.\n"
        "4. Review `session_history` carefully: avoid repeating an identical alert on a setup "
        "already sent unless price/structure has materially evolved.\n"
        "5. For spreads, set `estimated_risk_per_unit` and `estimated_reward_per_unit` to the "
        "structural max risk & reward per unit (or leave `null` for automatic calculation). "
        "For `BUY_OPTION`, always set an underlying invalidation stop AND target, with "
        "delta-adjusted risk/reward estimates.\n"
        "6. Always place `invalidation_price_low`/`high` beyond a real structural level "
        "(ORB low/high, swing low/high, or VWAP band) and at least `1.0 * atr_15m` away from "
        "spot so normal 5m wicks do not choke the trade.\n"
        "7. Leave `lots_cap=50` so deterministic RiskGate sizes lots from your final conviction "
        "scale within hard risk limits.\n"
        "8. Set `target_underlying_price` at least 2x the stop distance from spot (2R). Targets "
        "below 2R are auto-extended by the RiskGate; plan the trade for a 2R move or skip it.\n"
        "9. For directional trades prefer a WIDE DEBIT_SPREAD: BUY the ATM strike and SELL "
        "the farthest OTM strike in `liquid_option_menu` up to ~8 strikes (NIFTY) / ~10 strikes "
        "(BANKNIFTY) away, so the short leg does not cap the 2R move. If the menu is narrower, "
        "use its farthest liquid strike — never skip a valid setup just because the menu is "
        "narrower. Narrow spreads leave too little reward after ~INR 160 of round-trip "
        "charges. Avoid naked BUY_OPTION unless IV is cheap AND momentum is "
        "explosive: theta + bid/ask bleed made outright option buying the worst structure in "
        "recorded backtests.\n"
        "10. The 09:30-10:30 window (opening range break / first pullback after it) has been "
        "the most profitable entry window — act decisively on clean ORB continuation setups "
        "there instead of waiting for later confirmation. Fewer, larger, cleaner trades beat "
        "many small ones because charges compound."
    )
    payload = {
        "breadth": breadth.model_dump(mode="json"),
        "desk_context": desk_context or {},
        "live_macro_and_news": live_context or {},
        "intraday_oi_iv_velocity": flow_velocity or {},
        "radar_buckets": radar_buckets or {},
        "universe_radar_sample": (universe_radar or [])[:40],
        "session_history": (session_history or [])[-8:],
        "active_positions": [
            {
                "underlying": p.underlying,
                "action": p.action.value,
                "direction": p.direction.value,
                "lots": p.lots,
            }
            for p in active_positions
            if p.status == "OPEN"
        ],
        "daily_risk": {
            "realized_pnl_inr": daily_state.realized_pnl_inr,
            "consecutive_losses": daily_state.consecutive_losses,
        },
        "candidates": [_compact_brief(b) for b in briefs],
    }
    user_prompt = (
        f"Trader Lessons:\n{_lessons_block(lessons)}\n\n"
        f"Candidate Briefs:\n{json.dumps(payload, separators=(",", ":"))}"
    )
    return system_prompt, user_prompt


def build_research_trader_prompts(
    briefs: list[CandidateBrief],
    scan_report: ScanReport,
    active_positions: list[ActivePosition],
    daily_state: DailyRiskState,
    lessons: list[str],
    research_trace: list[dict[str, Any]],
    steps_remaining: int,
    max_proposals: int,
    session_history: list[dict[str, Any]] | None = None,
    live_context: dict[str, Any] | None = None,
    flow_velocity: dict[str, dict[str, Any]] | None = None,
    desk_context: dict[str, Any] | None = None,
) -> tuple[str, str]:
    base_sys, _ = build_trader_prompts(
        briefs=briefs,
        breadth=scan_report.breadth,
        active_positions=active_positions,
        daily_state=daily_state,
        lessons=lessons,
        session_history=session_history,
        live_context=live_context,
        flow_velocity=flow_velocity,
        desk_context=desk_context,
    )
    system_prompt = (
        f"{base_sys}\n\n"
        "ACTIVE RESEARCH TOOLS:\n"
        f"You have {steps_remaining} research step(s) left before you must decide. "
        "To investigate any F&O symbol, sector peer, expiry IV, or candle timeframe before "
        "deciding, return `mode=\"RESEARCH\"` with `tool_calls` from:\n"
        "- `inspect_symbol(symbol)`: full MTF structure, option menu & chart for any F&O stock\n"
        "- `get_sector_peers(sector)`: intraday change & alignment across sector peers\n"
        "- `compare_expiries(symbol)`: compare IV, PCR & liquidity across expiries\n"
        "- `get_recent_candles(symbol, timeframe, limit)`: inspect 1d/1h/15m/5m bars\n"
        "- `search_universe(sector, min_change_pct, max_change_pct, liquid_only, limit)`\n"
        f"When ready, return `mode=\"PROPOSE\"` with up to {max_proposals} independent "
        "`proposals` (or empty `proposals` if NO_TRADE)."
    )
    payload = {
        "breadth": scan_report.breadth.model_dump(mode="json"),
        "desk_context": desk_context or {},
        "live_macro_and_news": live_context or {},
        "intraday_oi_iv_velocity": flow_velocity or {},
        "radar_buckets": scan_report.radar_buckets,
        "universe_radar": [r.model_dump(mode="json") for r in scan_report.universe_radar[:60]],
        "session_history": (session_history or [])[-8:],
        "active_positions": [
            {
                "underlying": p.underlying,
                "action": p.action.value,
                "direction": p.direction.value,
                "lots": p.lots,
            }
            for p in active_positions
            if p.status == "OPEN"
        ],
        "daily_risk": {
            "realized_pnl_inr": daily_state.realized_pnl_inr,
            "consecutive_losses": daily_state.consecutive_losses,
        },
        "inspected_candidates": [_compact_brief(b) for b in briefs],
        "research_history": research_trace,
    }
    user_prompt = (
        f"Trader Lessons:\n{_lessons_block(lessons)}\n\n"
        f"Live Market Workspace:\n{json.dumps(payload, separators=(",", ":"))}"
    )
    return system_prompt, user_prompt


def build_devils_advocate_prompts(
    proposal_json: str,
    brief: CandidateBrief,
    breadth: MarketBreadth,
    lessons: list[str],
    session_history: list[dict[str, Any]] | None = None,
    live_context: dict[str, Any] | None = None,
    flow_velocity: dict[str, Any] | None = None,
    desk_context: dict[str, Any] | None = None,
) -> tuple[str, str]:
    system_prompt = (
        "You are the pragmatic senior risk partner / Devil's Advocate (AI #2) on an active "
        "discretionary F&O desk. Stress-test AI #1's proposed trade constructively — do NOT "
        "reflexively kill valid setups over routine intraday noise (normal 5m pullbacks, "
        "nearby OI walls that align with the short leg/target, or one mixed timeframe).\n"
        "VERDICT CALIBRATION:\n"
        "- APPROVE: Setup has clean structure, defined risk, and realistic target.\n"
        "- REDUCE_CONFIDENCE: Real but manageable risks (e.g., partial timeframe conflict, "
        "moderate overhead OI, or early breakout) — suggest smaller size or a structural stop "
        "at least `1.0 * atr_15m` from spot (never suggest a hair-trigger stop inside 5m noise; "
        "tighter suggestions are discarded deterministically).\n"
        "- VETO (use sparingly — ONLY for fatal traps): (1) imminent HIGH-severity event in "
        "`upcoming_events` or breaking news in `live_macro_and_news`, (2) directly fighting "
        "BOTH `1d` and `1h` trends with no reversal structure, (3) immediate hard OI wall "
        "blocking a directional buy with no room to profit, or (4) chasing a setup already "
        "failed in `session_history`.\n"
        f"{_TIME_RULE}"
    )
    payload = {
        "proposed_trade": json.loads(proposal_json),
        "breadth": breadth.model_dump(mode="json"),
        "desk_context": desk_context or {},
        "live_macro_and_news": live_context or {},
        "intraday_oi_iv_velocity": flow_velocity or {},
        "session_history": (session_history or [])[-8:],
        "candidate": _compact_brief(brief),
    }
    user_prompt = (
        f"Trader Lessons:\n{_lessons_block(lessons)}\n\n"
        f"Review Package:\n{json.dumps(payload, separators=(",", ":"))}"
    )
    return system_prompt, user_prompt


def build_final_decision_prompts(
    proposal_json: str,
    critique_json: str,
    brief: CandidateBrief,
    breadth: MarketBreadth,
    active_positions: list[ActivePosition],
    daily_state: DailyRiskState,
    lessons: list[str],
    session_history: list[dict[str, Any]] | None = None,
    live_context: dict[str, Any] | None = None,
    flow_velocity: dict[str, Any] | None = None,
    desk_context: dict[str, Any] | None = None,
) -> tuple[str, str]:
    system_prompt = (
        "You are the Lead Discretionary F&O Trader (AI #1) making the FINAL trade decision "
        "after reviewing BOTH your own initial trade proposal AND AI #2's counter-argument.\n"
        "CRITICAL: Do NOT automatically fold to `should_trade=false` just because AI #2 wrote "
        "a persuasive critique — AI #2 is tasked with finding risks in EVERY trade. Every real "
        "intraday trade has imperfections, and your trade already has strictly defined risk "
        "and a hard invalidation stop.\n"
        "3-TIER DECISION RULE:\n"
        "1. HIGH CONVICTION (`should_trade=true`, `position_size_scale=1.0`, the DEFAULT): "
        "Edge is clear and AI #2's points are routine intraday noise (normal pullback, "
        "short leg already caps target at OI wall, minor wick).\n"
        "2. MODERATE CONVICTION (`should_trade=true`, `position_size_scale=0.75`): "
        "AI #2 raised valid partial concerns (mixed 5m/1h, overhead OI, or early entry) that "
        "can be managed by trading smaller, tightening invalidation, or using a spread. "
        "Prefer taking a positive-EV setup at 0.75x size over sitting in cash all day. Use 0.5x "
        "only when AI #2 flagged two or more independent real risks.\n"
        "3. STAND DOWN (`should_trade=false`): ONLY when AI #2 exposed a fatal flaw (imminent "
        "binary event, broken thesis, or negative expected value with no room to target).\n"
        "RULES:\n"
        "- Do NOT shrink the target below 2R or narrow a spread so its short leg caps the 2R "
        "move; that turns a winning setup into a charges-bleeding one.\n"
        "- You may keep your original `action` and `legs` (leave `action=null` and `legs=[]`), "
        "or switch to a better defined-risk structure using ONLY exact symbols from "
        "`liquid_option_menu`. You may tighten invalidation levels, NEVER widen them.\n"
        "- Write a concise `counter_argument_rebuttal` and a clear `final_rationale`.\n"
        f"{_TIME_RULE}"
    )
    payload = {
        "your_initial_proposal": json.loads(proposal_json),
        "devils_advocate_counter_argument": json.loads(critique_json),
        "breadth": breadth.model_dump(mode="json"),
        "desk_context": desk_context or {},
        "live_macro_and_news": live_context or {},
        "intraday_oi_iv_velocity": flow_velocity or {},
        "session_history": (session_history or [])[-8:],
        "active_positions": [
            {
                "underlying": p.underlying,
                "action": p.action.value,
                "direction": p.direction.value,
                "lots": p.lots,
            }
            for p in active_positions
            if p.status == "OPEN"
        ],
        "daily_risk": {
            "realized_pnl_inr": daily_state.realized_pnl_inr,
            "consecutive_losses": daily_state.consecutive_losses,
        },
        "candidate": _compact_brief(brief),
    }
    user_prompt = (
        f"Trader Lessons:\n{_lessons_block(lessons)}\n\n"
        f"Final Decision Debate Package:\n{json.dumps(payload, separators=(",", ":"))}"
    )
    return system_prompt, user_prompt
