"""LangGraph tiered multi-agent discretionary trading workflow."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from ai_automator.agents.backends import LLMRouter
from ai_automator.agents.prompts import (
    build_devils_advocate_prompts,
    build_final_decision_prompts,
    build_research_trader_prompts,
    build_screener_prompts,
    build_trader_prompts,
)
from ai_automator.agents.schemas import (
    AgentCycleDecision,
    CritiqueOutput,
    CritiqueVerdict,
    FinalDecisionOutput,
    MarketRegime,
    ScreenerOutput,
    TraderProposal,
    TraderTurnOutput,
)
from ai_automator.agents.tools import ResearchToolbox, ToolCallRequest
from ai_automator.data.provider import IST
from ai_automator.execution_models import (
    ActivePosition,
    DailyRiskState,
    PositionDirection,
    TradeAction,
    TradeLeg,
    TradePlan,
)
from ai_automator.models import CandidateBrief, OptionContract, ScanReport


class TradingGraphState(TypedDict, total=False):
    scan_report: ScanReport
    active_positions: list[ActivePosition]
    daily_state: DailyRiskState
    lessons: list[str]
    session_history: list[dict[str, Any]]
    live_context: dict[str, Any]
    flow_velocity: dict[str, dict[str, Any]]
    desk_context: dict[str, Any]
    now_ist: datetime
    research_toolbox: ResearchToolbox | None

    screener: ScreenerOutput
    selected_briefs: list[CandidateBrief]
    research_step: int
    pending_tool_calls: list[ToolCallRequest]
    research_trace: list[dict[str, Any]]
    proposal: TraderProposal
    proposals: list[TraderProposal]
    critique: CritiqueOutput
    critiques: list[CritiqueOutput]
    final_decision: FinalDecisionOutput
    final_decisions: list[FinalDecisionOutput]
    trade_plan: TradePlan | None
    trade_plans: list[TradePlan]
    final_status: Literal["PLAN_READY", "NO_TRADE", "VETOED", "INVALID_LEGS"]
    status_reason: str
    backends_used: dict[str, str]


def _collect_chart_paths(briefs: list[CandidateBrief]) -> list[Path]:
    """Charts are intentionally omitted from LLM calls for speed and exact numerical precision."""
    return []


def _apply_tighter_invalidation(
    direction: PositionDirection,
    base_low: float | None,
    base_high: float | None,
    sug_low: float | None,
    sug_high: float | None,
    spot_price: float = 0.0,
    atr_15m: float | None = None,
) -> tuple[float | None, float | None]:
    """Apply suggested invalidation ONLY if tighter than base AND >= 1.0 * atr_15m from spot."""
    out_low = base_low
    out_high = base_high
    min_dist = (1.0 * atr_15m) if (atr_15m is not None and atr_15m > 0 and spot_price > 0) else 0.0

    if sug_low is not None and direction in {PositionDirection.BULLISH, PositionDirection.NEUTRAL}:
        too_close = min_dist > 0 and (spot_price - sug_low) < min_dist
        if not too_close and (out_low is None or sug_low > out_low):
            out_low = sug_low
    if sug_high is not None and direction in {PositionDirection.BEARISH, PositionDirection.NEUTRAL}:
        too_close = min_dist > 0 and (sug_high - spot_price) < min_dist
        if not too_close and (out_high is None or sug_high < out_high):
            out_high = sug_high
    return out_low, out_high


def _hydrate_trade_plan(
    proposal: TraderProposal,
    brief: CandidateBrief,
    critique: CritiqueOutput,
    now_ist: datetime,
    final_decision: FinalDecisionOutput | None = None,
) -> TradePlan | None:
    """Hydrate LLM leg references strictly against verified liquid_menu contracts."""
    menu_by_symbol: dict[str, OptionContract] = {
        c.symbol: c for c in brief.liquidity.liquid_menu
    }
    effective_action = (
        final_decision.action
        if final_decision is not None and final_decision.action is not None
        else proposal.action
    )
    effective_legs = (
        final_decision.legs
        if final_decision is not None and final_decision.legs
        else proposal.legs
    )
    effective_lots_cap = (
        final_decision.lots_cap
        if final_decision is not None and final_decision.lots_cap is not None
        else proposal.lots_cap
    )
    effective_target = (
        final_decision.target_underlying_price
        if final_decision is not None and final_decision.target_underlying_price is not None
        else proposal.target_underlying_price
    )

    hydrated_legs: list[TradeLeg] = []
    for p_leg in effective_legs:
        contract = menu_by_symbol.get(p_leg.symbol)
        if contract is None:
            return None
        exchange: Literal["NFO", "BFO"] = (
            "BFO" if brief.universe_item.symbol == "SENSEX" else "NFO"
        )
        hydrated_legs.append(
            TradeLeg(
                symbol=contract.symbol,
                exchange=exchange,
                underlying=contract.underlying,
                expiry=contract.expiry,
                strike=contract.strike,
                option_type=contract.option_type,
                side=p_leg.side,
                lot_size=contract.lot_size,
                ratio=p_leg.ratio,
                reference_price=contract.mid_price if contract.mid_price > 0 else contract.ltp,
                bid=contract.bid,
                ask=contract.ask,
            )
        )

    if not hydrated_legs:
        return None

    inv_low, inv_high = _apply_tighter_invalidation(
        direction=proposal.direction,
        base_low=proposal.invalidation_price_low,
        base_high=proposal.invalidation_price_high,
        sug_low=critique.suggested_tighter_invalidation_low,
        sug_high=critique.suggested_tighter_invalidation_high,
        spot_price=brief.structure.spot_price,
        atr_15m=brief.structure.atr_15m,
    )
    if final_decision is not None:
        inv_low, inv_high = _apply_tighter_invalidation(
            direction=proposal.direction,
            base_low=inv_low,
            base_high=inv_high,
            sug_low=final_decision.invalidation_price_low,
            sug_high=final_decision.invalidation_price_high,
            spot_price=brief.structure.spot_price,
            atr_15m=brief.structure.atr_15m,
        )

    da_notes = critique.counter_thesis
    if critique.risk_flags:
        da_notes = f"{da_notes} | Flags: {', '.join(critique.risk_flags)}".strip(" |")

    final_notes = ""
    size_scale = 1.0
    if final_decision is not None:
        size_scale = final_decision.position_size_scale
        parts = [
            p
            for p in (final_decision.final_rationale, final_decision.counter_argument_rebuttal)
            if p
        ]
        final_notes = " | ".join(parts)

    return TradePlan(
        plan_id=f"{brief.universe_item.symbol}-{now_ist.strftime('%Y%m%d%H%M%S')}",
        underlying=brief.universe_item.symbol,
        sector=brief.universe_item.sector,
        is_index=brief.universe_item.is_index,
        action=effective_action,
        direction=proposal.direction,
        legs=hydrated_legs,
        lots_cap=effective_lots_cap,
        invalidation_price_low=inv_low,
        invalidation_price_high=inv_high,
        target_underlying_price=effective_target,
        estimated_risk_per_unit=proposal.estimated_risk_per_unit,
        estimated_reward_per_unit=proposal.estimated_reward_per_unit,
        estimated_margin_per_lot_inr=proposal.estimated_margin_per_lot_inr,
        position_size_scale=size_scale,
        thesis=proposal.thesis,
        devils_advocate_notes=da_notes,
        final_decision_notes=final_notes,
    )


class DiscretionaryTradingGraph:
    """LangGraph orchestrator with optional bounded research loop & multi-proposal support."""

    def __init__(
        self,
        router: LLMRouter,
        max_research_steps: int = 3,
        max_proposals_per_cycle: int = 2,
        enable_final_synthesis: bool = True,
        bypass_screener: bool = False,
    ) -> None:
        self.router = router
        self.max_research_steps = max_research_steps
        self.max_proposals_per_cycle = max_proposals_per_cycle
        self.enable_final_synthesis = enable_final_synthesis
        self.bypass_screener = bypass_screener
        self._graph = self._compile()

    def _compile(self):
        workflow = StateGraph(TradingGraphState)
        workflow.add_node("screen_candidates", self._screen_candidates_node)
        workflow.add_node("draft_trade_proposal", self._draft_trade_proposal_node)
        workflow.add_node("execute_research_tools", self._execute_research_tools_node)
        workflow.add_node("critique_proposal", self._critique_proposal_node)
        workflow.add_node("synthesize_decision", self._synthesize_decision_node)
        workflow.add_node("finalize_plan", self._finalize_plan_node)

        workflow.set_entry_point("screen_candidates")
        workflow.add_conditional_edges(
            "screen_candidates",
            self._route_after_screener,
            {"draft": "draft_trade_proposal", "done": END},
        )
        workflow.add_conditional_edges(
            "draft_trade_proposal",
            self._route_after_trader,
            {
                "research": "execute_research_tools",
                "critique": "critique_proposal",
                "done": END,
            },
        )
        workflow.add_edge("execute_research_tools", "draft_trade_proposal")
        if self.enable_final_synthesis:
            workflow.add_edge("critique_proposal", "synthesize_decision")
            workflow.add_edge("synthesize_decision", "finalize_plan")
        else:
            workflow.add_edge("critique_proposal", "finalize_plan")
        workflow.add_edge("finalize_plan", END)
        return workflow.compile()

    async def _screen_candidates_node(self, state: TradingGraphState) -> dict:
        report = state["scan_report"]
        lessons = state.get("lessons", [])
        backends_used = dict(state.get("backends_used", {}))

        if not report.shortlisted:
            empty_scr = ScreenerOutput(
                market_regime=MarketRegime.CHOPPY,
                regime_rationale="No candidates passed Stage-1 F&O scanner & liquidity gate",
                selected_symbols=[],
                skip_cycle=True,
            )
            return {
                "screener": empty_scr,
                "selected_briefs": [],
                "final_status": "NO_TRADE",
                "status_reason": empty_scr.regime_rationale,
                "backends_used": backends_used,
            }

        if self.bypass_screener:
            ad = report.breadth.ad_ratio
            if ad >= 1.5:
                inferred_regime = MarketRegime.TRENDING_BULL
            elif ad <= 0.67:
                inferred_regime = MarketRegime.TRENDING_BEAR
            else:
                inferred_regime = MarketRegime.RANGE_BOUND
            bypass_scr = ScreenerOutput(
                market_regime=inferred_regime,
                regime_rationale=(
                    "Screener bypassed; all shortlisted candidates forwarded directly to AI #1"
                ),
                selected_symbols=[b.universe_item.symbol for b in report.shortlisted],
                skip_cycle=False,
            )
            return {
                "screener": bypass_scr,
                "selected_briefs": list(report.shortlisted),
                "research_step": 0,
                "research_trace": [],
                "backends_used": backends_used,
            }

        sys_p, usr_p = build_screener_prompts(report, lessons)
        images = _collect_chart_paths(report.shortlisted)
        screener_out = await self.router.generate_structured(
            role="screener",
            system_prompt=sys_p,
            user_prompt=usr_p,
            response_model=ScreenerOutput,
            image_paths=images,
        )
        backends_used["screener"] = self.router.last_used_backend.get("screener", "")

        by_sym = {b.universe_item.symbol: b for b in report.shortlisted}
        selected = [by_sym[s] for s in screener_out.selected_symbols if s in by_sym]

        if screener_out.skip_cycle or not selected:
            return {
                "screener": screener_out,
                "selected_briefs": [],
                "final_status": "NO_TRADE",
                "status_reason": screener_out.regime_rationale or "Screener skipped cycle",
                "backends_used": backends_used,
            }

        return {
            "screener": screener_out,
            "selected_briefs": selected,
            "research_step": 0,
            "research_trace": [],
            "backends_used": backends_used,
        }

    def _route_after_screener(self, state: TradingGraphState) -> str:
        if state.get("final_status") == "NO_TRADE":
            return "done"
        return "draft"

    async def _draft_trade_proposal_node(self, state: TradingGraphState) -> dict:
        selected = list(state["selected_briefs"])
        report = state["scan_report"]
        backends_used = dict(state.get("backends_used", {}))
        toolbox = state.get("research_toolbox")

        # Legacy fast single-shot path when no ResearchToolbox is provided
        if toolbox is None:
            sys_p, usr_p = build_trader_prompts(
                briefs=selected,
                breadth=report.breadth,
                active_positions=state.get("active_positions", []),
                daily_state=state["daily_state"],
                lessons=state.get("lessons", []),
                radar_buckets=report.radar_buckets,
                universe_radar=[r.model_dump(mode="json") for r in report.universe_radar],
                session_history=state.get("session_history", []),
                live_context=state.get("live_context", {}),
                flow_velocity=state.get("flow_velocity", {}),
                desk_context=state.get("desk_context", {}),
            )
            proposal = await self.router.generate_structured(
                role="trader",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=TraderProposal,
                image_paths=_collect_chart_paths(selected),
            )
            backends_used["trader"] = self.router.last_used_backend.get("trader", "")

            if not proposal.should_trade or proposal.action == TradeAction.NO_TRADE:
                return {
                    "proposal": proposal,
                    "proposals": [proposal],
                    "final_status": "NO_TRADE",
                    "status_reason": proposal.thesis or "Trader elected NO_TRADE",
                    "backends_used": backends_used,
                }
            return {
                "proposal": proposal,
                "proposals": [proposal],
                "pending_tool_calls": [],
                "backends_used": backends_used,
            }

        # Active tool-calling research & multi-proposal path
        step = state.get("research_step", 0)
        trace = list(state.get("research_trace", []))
        steps_left = max(0, self.max_research_steps - step)

        sys_p, usr_p = build_research_trader_prompts(
            briefs=selected,
            scan_report=report,
            active_positions=state.get("active_positions", []),
            daily_state=state["daily_state"],
            lessons=state.get("lessons", []),
            research_trace=trace,
            steps_remaining=steps_left,
            max_proposals=self.max_proposals_per_cycle,
            session_history=state.get("session_history", []),
            live_context=state.get("live_context", {}),
            flow_velocity=state.get("flow_velocity", {}),
            desk_context=state.get("desk_context", {}),
        )
        turn = await self.router.generate_structured(
            role="trader",
            system_prompt=sys_p,
            user_prompt=usr_p,
            response_model=TraderTurnOutput,
            image_paths=_collect_chart_paths(selected),
        )
        backends_used["trader"] = self.router.last_used_backend.get("trader", "")

        if turn.mode == "RESEARCH" and turn.tool_calls and steps_left > 0:
            return {
                "pending_tool_calls": turn.tool_calls[:5],
                "backends_used": backends_used,
            }

        valid_props = [
            p
            for p in turn.proposals[: self.max_proposals_per_cycle]
            if p.should_trade and p.action != TradeAction.NO_TRADE
        ]
        if not valid_props:
            no_trade = TraderProposal(
                should_trade=False,
                action=TradeAction.NO_TRADE,
                thesis=turn.reasoning or "Trader elected NO_TRADE",
            )
            return {
                "proposal": no_trade,
                "proposals": [],
                "pending_tool_calls": [],
                "final_status": "NO_TRADE",
                "status_reason": no_trade.thesis,
                "backends_used": backends_used,
            }
        return {
            "proposal": valid_props[0],
            "proposals": valid_props,
            "pending_tool_calls": [],
            "backends_used": backends_used,
        }

    def _route_after_trader(self, state: TradingGraphState) -> str:
        if state.get("final_status") == "NO_TRADE":
            return "done"
        if state.get("pending_tool_calls"):
            return "research"
        return "critique"

    async def _execute_research_tools_node(self, state: TradingGraphState) -> dict:
        toolbox = state["research_toolbox"]
        calls = state.get("pending_tool_calls", [])
        trace = list(state.get("research_trace", []))
        selected = list(state["selected_briefs"])
        seen_syms = {b.universe_item.symbol for b in selected}

        if toolbox is not None:
            for call in calls:
                res = await toolbox.execute(call)
                trace.append(res.model_dump(mode="json"))
            for sym, brief in toolbox.discovered_briefs.items():
                if sym not in seen_syms:
                    selected.append(brief)
                    seen_syms.add(sym)

        return {
            "research_step": state.get("research_step", 0) + 1,
            "research_trace": trace,
            "selected_briefs": selected,
            "pending_tool_calls": [],
        }

    async def _critique_proposal_node(self, state: TradingGraphState) -> dict:
        proposals = state.get("proposals") or [state["proposal"]]
        selected = state["selected_briefs"]
        report = state["scan_report"]
        backends_used = dict(state.get("backends_used", {}))

        async def _critique(prop: TraderProposal) -> CritiqueOutput:
            brief = next(
                (b for b in selected if b.universe_item.symbol == prop.underlying),
                selected[0],
            )
            sys_p, usr_p = build_devils_advocate_prompts(
                proposal_json=prop.model_dump_json(),
                brief=brief,
                breadth=report.breadth,
                lessons=state.get("lessons", []),
                session_history=state.get("session_history", []),
                live_context=state.get("live_context", {}),
                flow_velocity=state.get("flow_velocity", {}).get(prop.underlying, {}),
                desk_context=state.get("desk_context", {}),
            )
            return await self.router.generate_structured(
                role="devils_advocate",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=CritiqueOutput,
                image_paths=_collect_chart_paths([brief]),
            )

        # Independent per-proposal critiques run concurrently; gather preserves order.
        critiques: list[CritiqueOutput] = list(
            await asyncio.gather(*(_critique(p) for p in proposals))
        )

        backends_used["devils_advocate"] = self.router.last_used_backend.get(
            "devils_advocate", ""
        )
        return {
            "critique": critiques[0],
            "critiques": critiques,
            "backends_used": backends_used,
        }

    async def _synthesize_decision_node(self, state: TradingGraphState) -> dict:
        """AI #1 weighs its own initial proposal against AI #2's counter-argument."""
        proposals = state.get("proposals") or [state["proposal"]]
        critiques = state.get("critiques") or [state["critique"]]
        selected = state["selected_briefs"]
        report = state["scan_report"]
        backends_used = dict(state.get("backends_used", {}))

        async def _decide(prop: TraderProposal, critique: CritiqueOutput) -> FinalDecisionOutput:
            brief = next(
                (b for b in selected if b.universe_item.symbol == prop.underlying),
                selected[0],
            )
            sys_p, usr_p = build_final_decision_prompts(
                proposal_json=prop.model_dump_json(),
                critique_json=critique.model_dump_json(),
                brief=brief,
                breadth=report.breadth,
                active_positions=state.get("active_positions", []),
                daily_state=state["daily_state"],
                lessons=state.get("lessons", []),
                session_history=state.get("session_history", []),
                live_context=state.get("live_context", {}),
                flow_velocity=state.get("flow_velocity", {}).get(prop.underlying, {}),
                desk_context=state.get("desk_context", {}),
            )
            return await self.router.generate_structured(
                role="trader",
                system_prompt=sys_p,
                user_prompt=usr_p,
                response_model=FinalDecisionOutput,
                image_paths=_collect_chart_paths([brief]),
            )

        # Independent per-proposal final decisions run concurrently; gather preserves order.
        decisions: list[FinalDecisionOutput] = list(
            await asyncio.gather(
                *(_decide(p, c) for p, c in zip(proposals, critiques, strict=True))
            )
        )

        backends_used["final_decision"] = self.router.last_used_backend.get("trader", "")
        return {
            "final_decision": decisions[0],
            "final_decisions": decisions,
            "backends_used": backends_used,
        }

    async def _finalize_plan_node(self, state: TradingGraphState) -> dict:
        proposals = state.get("proposals") or [state["proposal"]]
        critiques = state.get("critiques") or [state["critique"]]
        final_decisions = state.get("final_decisions")
        selected = state["selected_briefs"]
        toolbox = state.get("research_toolbox")
        now_ist = state.get("now_ist") or datetime.now(tz=IST)

        by_sym: dict[str, CandidateBrief] = {b.universe_item.symbol: b for b in selected}
        if toolbox is not None:
            for sym, brief in toolbox.discovered_briefs.items():
                by_sym.setdefault(sym, brief)

        plans: list[TradePlan] = []
        vetoed_reasons: list[str] = []
        stood_down_reasons: list[str] = []
        invalid_reasons: list[str] = []

        for idx, (prop, critique) in enumerate(zip(proposals, critiques, strict=True)):
            final_dec = (
                final_decisions[idx]
                if final_decisions is not None and idx < len(final_decisions)
                else None
            )
            if final_dec is not None:
                if not final_dec.should_trade:
                    reason = (
                        final_dec.final_rationale
                        or critique.counter_thesis
                        or f"AI #1 stood down on {prop.underlying} after counter-argument"
                    )
                    if critique.verdict == CritiqueVerdict.VETO:
                        vetoed_reasons.append(reason)
                    else:
                        stood_down_reasons.append(reason)
                    continue
            elif critique.verdict == CritiqueVerdict.VETO:
                vetoed_reasons.append(
                    critique.counter_thesis or f"Vetoed {prop.underlying} by Devil's Advocate"
                )
                continue

            brief = by_sym.get(prop.underlying)
            if brief is None:
                invalid_reasons.append(
                    f"Proposed underlying {prop.underlying!r} not in shortlist"
                )
                continue
            plan = _hydrate_trade_plan(
                proposal=prop,
                brief=brief,
                critique=critique,
                now_ist=now_ist,
                final_decision=final_dec,
            )
            if plan is None:
                invalid_reasons.append(
                    f"Proposed leg symbol(s) for {prop.underlying} missing from liquid_menu"
                )
                continue
            plans.append(plan)

        if plans:
            return {
                "trade_plan": plans[0],
                "trade_plans": plans,
                "final_status": "PLAN_READY",
                "status_reason": f"Approved {len(plans)} trade plan(s)",
            }
        if invalid_reasons and not vetoed_reasons and not stood_down_reasons:
            return {
                "trade_plan": None,
                "trade_plans": [],
                "final_status": "INVALID_LEGS",
                "status_reason": "; ".join(invalid_reasons),
            }
        if vetoed_reasons:
            return {
                "trade_plan": None,
                "trade_plans": [],
                "final_status": "VETOED",
                "status_reason": "; ".join(vetoed_reasons),
            }
        if stood_down_reasons:
            return {
                "trade_plan": None,
                "trade_plans": [],
                "final_status": "NO_TRADE",
                "status_reason": "; ".join(stood_down_reasons),
            }
        return {
            "trade_plan": None,
            "trade_plans": [],
            "final_status": "NO_TRADE",
            "status_reason": "No executable trade plans produced",
        }

    async def run_cycle(
        self,
        scan_report: ScanReport,
        active_positions: list[ActivePosition],
        daily_state: DailyRiskState,
        lessons: list[str] | None = None,
        now_ist: datetime | None = None,
        research_toolbox: ResearchToolbox | None = None,
        session_history: list[dict[str, Any]] | None = None,
        live_context: dict[str, Any] | None = None,
        flow_velocity: dict[str, dict[str, Any]] | None = None,
        desk_context: dict[str, Any] | None = None,
    ) -> AgentCycleDecision:
        """Run one full multimodal Screener -> (Research) -> Trader -> Devil's Advocate cycle."""
        ts = now_ist or scan_report.timestamp
        initial: TradingGraphState = {
            "scan_report": scan_report,
            "active_positions": active_positions,
            "daily_state": daily_state,
            "lessons": lessons or [],
            "session_history": session_history or [],
            "live_context": live_context or {},
            "flow_velocity": flow_velocity or {},
            "desk_context": desk_context or {},
            "now_ist": ts,
            "research_toolbox": research_toolbox,
            "backends_used": {},
        }
        final_state = await self._graph.ainvoke(initial)
        plans = final_state.get("trade_plans") or (
            [final_state["trade_plan"]] if final_state.get("trade_plan") else []
        )
        return AgentCycleDecision(
            timestamp=ts,
            screener=final_state["screener"],
            proposal=final_state.get("proposal"),
            proposals=final_state.get("proposals", []),
            critique=final_state.get("critique"),
            critiques=final_state.get("critiques", []),
            final_decision=final_state.get("final_decision"),
            final_decisions=final_state.get("final_decisions", []),
            trade_plan=final_state.get("trade_plan"),
            trade_plans=plans,
            research_trace=final_state.get("research_trace", []),
            final_status=final_state["final_status"],
            status_reason=final_state.get("status_reason", ""),
            backends_used=final_state.get("backends_used", {}),
        )
