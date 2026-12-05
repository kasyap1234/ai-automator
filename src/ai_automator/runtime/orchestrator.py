"""End-to-end advisory trading orchestrator: Scan -> AI #1 -> AI #2 -> AI #1 Final -> Telegram."""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, time
from typing import Any

from pydantic import BaseModel, Field

from ai_automator.agents.graph import DiscretionaryTradingGraph
from ai_automator.agents.schemas import AgentCycleDecision
from ai_automator.agents.tools import ResearchToolbox
from ai_automator.config import AppConfig
from ai_automator.data.events import EventCalendar
from ai_automator.data.live_context import LiveContextFetcher
from ai_automator.data.provider import IST, MarketDataProvider
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    ActivePosition,
    OptionType,
    OrderSide,
    PositionDirection,
    PositionLeg,
    RiskVerdict,
    TradeAction,
)
from ai_automator.interfaces.telegram import (
    AlertNotifier,
    NullNotifier,
    StrategyAdvisory,
    entry_cash_per_unit,
    legs_quantity,
    net_delta_per_unit,
)
from ai_automator.market_calendar import fo_close_time
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.levels import enforce_plan_levels
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.advisory_tracker import AdvisoryAlert, AdvisoryTracker, money_pnl
from ai_automator.runtime.watchdog import FeedWatchdog
from ai_automator.scanner.engine import FnOScannerEngine
from ai_automator.strategies.live_engine import (
    RulesDecisionEngine,
    _closed_only,
    events_from_calendar,
)
from ai_automator.strategies.playbook import PlaybookParams, book_of

logger = logging.getLogger(__name__)

INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX"}

INDEX_HEAVYWEIGHTS = (
    "HDFCBANK",
    "RELIANCE",
    "ICICIBANK",
    "INFY",
    "TCS",
    "ITC",
    "LT",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
)


class CycleResult(BaseModel):
    timestamp: datetime
    decision: AgentCycleDecision | None = None
    risk_verdict: RiskVerdict | None = None
    advisories: list[StrategyAdvisory] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class TradingEngineOrchestrator:
    """Coordinates Stage-1 scanning, 2-AI debate + synthesis, RiskGate sizing, and Telegram."""

    def __init__(
        self,
        config: AppConfig,
        provider: MarketDataProvider,
        scanner: FnOScannerEngine,
        graph: DiscretionaryTradingGraph,
        risk_gate: RiskGate,
        risk_store: RiskStateStore,
        notifier: AlertNotifier | None = None,
        watchdog: FeedWatchdog | None = None,
        enable_research_tools: bool = False,
        account_snapshot: AccountMarginSnapshot | None = None,
        context_fetcher: LiveContextFetcher | None = None,
        advisory_tracker: AdvisoryTracker | None = None,
    ) -> None:
        self.config = config
        self.provider = provider
        self.scanner = scanner
        self.graph = graph
        self.risk_gate = risk_gate
        self.risk_store = risk_store
        self.notifier = notifier or NullNotifier()
        # real time, for send cutoffs: a late cycle's now_ist is backdated to its slot
        self.wall_clock = lambda: datetime.now(tz=IST)
        self.watchdog = watchdog or FeedWatchdog(config.runtime)
        self.enable_research_tools = enable_research_tools
        self._account_snapshot = account_snapshot
        self.context_fetcher = context_fetcher
        self.advisory_tracker = advisory_tracker or AdvisoryTracker(config.storage.sqlite_path)
        self._blind_spot_warned: set[tuple[date, str]] = set()
        self.rules_engine: RulesDecisionEngine | None = None
        if config.runtime.decision_engine == "rules":
            params = PlaybookParams()
            if config.runtime.rules_strategies:
                from dataclasses import replace as _replace

                params = _replace(params, enabled=tuple(config.runtime.rules_strategies))
            self.rules_engine = RulesDecisionEngine(
                provider,
                params=params,
                events=events_from_calendar(EventCalendar.from_yaml(config.storage.events_path)),
                liquidity=config.liquidity,
            )
        self.shadow = None
        if self.rules_engine is not None and config.runtime.shadow_books:
            from ai_automator.runtime.shadow import ShadowRunner

            self.shadow = ShadowRunner(
                self,
                config.runtime.shadow_books,
                config.runtime.shadow_dir,
                self.rules_engine.params,
            )
        self.paused_entries: bool = False
        self._session_date: date | None = None
        self._session_memory: list[dict[str, Any]] = []
        self._flow_snapshots: dict[str, list[dict[str, Any]]] = {}

    def _get_session_history(self, trading_date: date) -> list[dict[str, Any]]:
        if self._session_date != trading_date:
            self._session_date = trading_date
            self._session_memory = []
            self._flow_snapshots = {}
        return list(self._session_memory)

    def _update_and_compute_flow_velocity(
        self,
        now_ist: datetime,
        briefs_by_sym: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Track per-symbol intraday OI/IV snapshots and compute 15m-60m flow velocity."""
        if self._session_date != now_ist.date():
            self._session_date = now_ist.date()
            self._session_memory = []
            self._flow_snapshots = {}

        velocity_out: dict[str, dict[str, Any]] = {}
        for sym, brief in briefs_by_sym.items():
            deriv = brief.derivatives
            snap = {
                "ts": now_ist,
                "spot": brief.structure.spot_price,
                "pcr_oi": deriv.pcr_oi,
                "atm_iv": deriv.atm_iv,
                "futures_basis_pct": deriv.futures_basis_pct,
                "call_wall_strike": deriv.call_oi_wall.strike if deriv.call_oi_wall else None,
                "call_wall_oi": deriv.call_oi_wall.oi if deriv.call_oi_wall else None,
                "put_wall_strike": deriv.put_oi_wall.strike if deriv.put_oi_wall else None,
                "put_wall_oi": deriv.put_oi_wall.oi if deriv.put_oi_wall else None,
            }
            history = self._flow_snapshots.setdefault(sym, [])
            if history:
                # Compare against oldest snapshot within ~60 minutes (at least 1 bar back)
                ref = history[0]
                for prev in history:
                    age_min = (now_ist - prev["ts"]).total_seconds() / 60.0
                    if 15.0 <= age_min <= 65.0:
                        ref = prev
                        break
                lookback_min = round((now_ist - ref["ts"]).total_seconds() / 60.0, 1)
                vel: dict[str, Any] = {"lookback_minutes": lookback_min}
                if snap["pcr_oi"] is not None and ref["pcr_oi"] is not None:
                    vel["pcr_oi_delta"] = round(snap["pcr_oi"] - ref["pcr_oi"], 3)
                if snap["atm_iv"] is not None and ref["atm_iv"] is not None:
                    vel["atm_iv_delta"] = round(snap["atm_iv"] - ref["atm_iv"], 2)
                if snap["futures_basis_pct"] is not None and ref["futures_basis_pct"] is not None:
                    vel["futures_basis_pct_delta"] = round(
                        snap["futures_basis_pct"] - ref["futures_basis_pct"], 3
                    )
                if (
                    snap["call_wall_oi"]
                    and ref["call_wall_oi"]
                    and snap["call_wall_strike"] == ref["call_wall_strike"]
                ):
                    chg = (snap["call_wall_oi"] - ref["call_wall_oi"]) / ref["call_wall_oi"] * 100.0
                    vel["call_wall_oi_delta_pct"] = round(chg, 2)
                    vel["call_wall_trend"] = (
                        "UNWINDING" if chg <= -5.0 else ("BUILDING" if chg >= 5.0 else "STEADY")
                    )
                if (
                    snap["put_wall_oi"]
                    and ref["put_wall_oi"]
                    and snap["put_wall_strike"] == ref["put_wall_strike"]
                ):
                    chg = (snap["put_wall_oi"] - ref["put_wall_oi"]) / ref["put_wall_oi"] * 100.0
                    vel["put_wall_oi_delta_pct"] = round(chg, 2)
                    vel["put_wall_trend"] = (
                        "UNWINDING" if chg <= -5.0 else ("BUILDING" if chg >= 5.0 else "STEADY")
                    )
                velocity_out[sym] = vel

            history.append(snap)
            if len(history) > 6:
                self._flow_snapshots[sym] = history[-6:]

        return velocity_out

    def _record_session_memory(
        self,
        now_ist: datetime,
        regime: str,
        spot_prices: dict[str, float],
        decision: AgentCycleDecision,
        advisories: list[StrategyAdvisory],
    ) -> None:
        if self._session_date != now_ist.date():
            self._session_date = now_ist.date()
            self._session_memory = []
        entry: dict[str, Any] = {
            "time_ist": now_ist.strftime("%H:%M"),
            "regime": regime,
            "spot_prices": spot_prices,
            "final_status": decision.final_status,
            "advisories": [
                {
                    "underlying": adv.underlying,
                    "verdict": adv.verdict_label,
                    "action": adv.action,
                    "direction": adv.direction,
                    "lots": adv.approved_lots,
                    "size_scale": adv.position_size_scale,
                    "final_call": adv.final_decision_rationale[:140],
                }
                for adv in advisories
            ],
        }
        self._session_memory.append(entry)
        if len(self._session_memory) > 12:
            self._session_memory = self._session_memory[-12:]

    def _get_account_snapshot(
        self, now_ist: datetime, positions: list[ActivePosition] | None = None
    ) -> AccountMarginSnapshot:
        if self._account_snapshot is not None:
            return self._account_snapshot
        col_total = self.config.upstox.paper_collateral_inr
        used = sum(p.margin_used_inr for p in positions or [] if p.status == "OPEN")
        return AccountMarginSnapshot(
            timestamp=now_ist,
            cash_balance_inr=(
                self.config.upstox.paper_cash_inr
                + min(0.0, self.advisory_tracker.confirmed_pnl_total())
                + min(
                    0.0,
                    self.risk_store.load_daily_state(now_ist.date()).advisory_unrealized_pnl_inr,
                )
            ),
            liquidbees_value_inr=col_total * self.config.collateral.liquidbees_pct,
            niftybees_value_inr=col_total * self.config.collateral.niftybees_pct,
            utilized_margin_inr=used,
        )

    async def startup_check(self, now_ist: datetime | None = None) -> bool:
        feed_ok = await self.provider.ping()
        if not feed_ok:
            await self.notifier.send_alert(
                "Startup Feed Warning",
                "Market data ping failed at startup (check the Upstox access token in the "
                "environment). Will keep retrying.",
                urgent=True,
            )
            return feed_ok
        rt = self.config.runtime
        today = (now_ist or datetime.now(tz=IST)).date()
        stale = self.advisory_tracker.close_stale_intraday(today)
        if stale:
            logger.warning("%d overdue MIS advisories still require broker confirmation", stale)
        open_n = len(self.advisory_tracker.get_open_tracked())
        await self.notifier.send_alert(
            "Advisory daemon online",
            f"Feed OK | engine `{rt.decision_engine}` | symbols "
            f"`{', '.join(rt.rules_symbols)}` | open tracked advisories: `{open_n}`. "
            "Exit alerts do not confirm broker closure. Use /status to review reserved exposure.",
            urgent=False,
        )
        return feed_ok

    async def check_watchdog(self, now_ist: datetime) -> None:
        feed_ok = await self.provider.ping()
        for event in self.watchdog.evaluate(now_ist=now_ist, feed_ok=feed_ok):
            urgent = event.kind == "FEED_DISCONNECTED" or "FAILED" in event.message
            await self.notifier.send_alert(event.kind, event.message, urgent=urgent)

    async def _deliver_alert(self, alert: AdvisoryAlert) -> bool:
        try:
            await self.notifier.send_alert(alert.title, alert.body, urgent=alert.urgent)
            return True
        except Exception as exc:
            logger.error("Failed to deliver alert %r (will retry): %s", alert.title, exc)
            return False

    def confirm_advisory_close(self, args: str | None) -> str:
        """Operator assertion, not a broker fill: /closed ID NET_PNL_INR after all legs exit."""
        try:
            ident, value = (args or "").split()
            advisory_id, pnl = int(ident), float(value)
            if not math.isfinite(pnl):
                raise ValueError
        except ValueError:
            return "Usage: /closed ID NET_PNL_INR (all legs closed; signed P&L after charges)"
        adv = self.advisory_tracker.get_advisory(advisory_id)
        if adv is None or adv.verdict_label != "TAKE_TRADE":
            return "No matching trade advisory."
        if self.risk_store.db_path.resolve() != self.advisory_tracker.db_path.resolve():
            return "Cannot confirm: advisory and risk ledgers must use the same database."
        now = self.wall_clock().astimezone(IST)
        account = self._get_account_snapshot(now, self._tracked_as_positions(now))
        from ai_automator.risk.collateral import compute_collateral_summary

        capital = compute_collateral_summary(
            account, self.config.collateral, self.config.risk.max_collateral_utilization_pct
        ).total_effective_capital_inr
        closed = self.advisory_tracker.confirm_closed(
            advisory_id,
            pnl,
            now,
            lambda state: self.risk_gate.record_trade_closed(
                state,
                adv.underlying,
                pnl,
                adv.exit_reason in AdvisoryTracker.STOP_REASONS,
                now,
                total_effective_capital_inr=capital,
            ),
        )
        if not closed:
            return f"Advisory #{advisory_id} already closed; P&L was not counted again."
        return f"Confirmed #{advisory_id} closed. Operator-reported NET P&L INR {pnl:+,.2f}."

    async def _refresh_advisory_marks(self, now_ist: datetime) -> bool:
        """Conservative open loss since entry, separate from operator-confirmed realized P&L.

        Missing executable marks block entries rather than silently becoming zero MTM.
        Overnight loss is not reset at midnight; this is a loss guard, not daily-return data.
        """
        tracked = self.advisory_tracker.get_open_tracked()
        # An entry whose delivery is unknown blocks entries until it is resolved to OPEN
        # (check_advisory_alerts, within a minute). EXIT_REQUESTED positions do not block:
        # their margin and loss stay reserved until /closed, as for any open position.
        if any(a.status == "ENTRY_UNCONFIRMED" for a in tracked):
            return False
        symbols = sorted({leg["symbol"] for a in tracked for leg in a.legs})
        quotes = {}
        if symbols:
            try:
                quotes = await self.provider.get_quotes(symbols)
            except Exception as exc:
                logger.warning("Entry blocked: advisory marks unavailable: %s", exc)
                return False
        marks = [money_pnl(a.legs, a.approved_lots, quotes) for a in tracked]
        if any(m is None for m in marks):
            return False
        state = self.risk_store.load_daily_state(now_ist.date())
        state.advisory_unrealized_pnl_inr = sum(min(0.0, m[0]) for m in marks if m is not None)
        self.risk_store.save_daily_state(state)
        return True

    async def check_advisory_alerts(self, now_ist: datetime) -> list[AdvisoryAlert]:
        """Monitor open tracked advisories for SL / Target / premium / time / EOD alerts."""
        if self.rules_engine is not None:
            # roll the day first so stops recorded now survive the next decision cycle
            self._rehydrate_rules_memory(now_ist)
        # entries whose Telegram send failed or was cut off may still have been delivered
        self.advisory_tracker.resolve_unconfirmed_entries(now_ist)
        open_tracked = self.advisory_tracker.get_open_tracked(trading_date=now_ist.date())
        meta = {a.advisory_id: (a.strategy, a.direction) for a in open_tracked}
        spot_by_sym = await self._closed_bar_spots(
            sorted({a.underlying for a in open_tracked}), now_ist
        )
        await self._fill_missing_spots(now_ist, open_tracked, spot_by_sym)
        leg_quotes: dict[str, Any] = {}
        symbols = sorted(
            {
                leg["symbol"]
                for a in open_tracked  # every structure: exit alerts carry money P&L
                if a.legs
                for leg in a.legs
            }
        )
        get_quotes = getattr(self.provider, "get_quotes", None)
        if symbols and get_quotes is not None:
            try:
                leg_quotes = await get_quotes(symbols)
            except Exception as exc:
                logger.warning("Option leg quotes failed (premium exits skipped): %s", exc)
        alerts = self.advisory_tracker.evaluate_live_alerts(
            spot_by_symbol=spot_by_sym,
            now_ist=now_ist,
            squareoff_ist=self.config.risk.auto_squareoff_ist,
            leg_quotes=leg_quotes,
        )
        for alert in alerts:
            strategy, direction = meta.get(alert.advisory_id, ("", ""))
            is_stop = alert.title.startswith(("EXIT ALERT", "TRAIL STOP HIT"))
            if self.rules_engine is not None and strategy and is_stop:
                self.rules_engine.record_stop(alert.underlying, strategy, direction)
        # The outbox and exit request were committed together. Delivery is at-least-once:
        # Telegram timeouts can repeat a message, but never free the position's risk budget.
        for alert in self.advisory_tracker.pending_alerts():
            if await self._deliver_alert(alert):
                self.advisory_tracker.mark_alert_delivered(alert.alert_id)
        if self.shadow is not None:
            try:
                await self.shadow.check_exits(now_ist, spot_by_sym)
            except Exception as exc:
                logger.warning("Shadow exit check failed: %s", exc)
        return alerts

    async def _closed_bar_spots(self, symbols: list[str], now_ist: datetime) -> dict[str, float]:
        """Spot = close of today's last CLOSED 5m bar (the backtest's bar-close rule); never
        yesterday's close when the intraday feed is down or not yet open."""
        out: dict[str, float] = {}
        for sym in symbols:
            try:
                df = await self.provider.get_candles(sym, "5m", limit=3, as_of=now_ist)
            except Exception as exc:
                logger.warning("Spot for %s unavailable: %s", sym, exc)
                continue
            df = _closed_only(df, "5m", now_ist) if not df.empty else df
            if not df.empty and df.index[-1].date() == now_ist.date():
                out[sym] = float(df["close"].iloc[-1])
        return out

    async def _fill_missing_spots(
        self, now_ist: datetime, open_tracked: list, spot_by_sym: dict[str, float]
    ) -> None:
        """Without today's 5m bars (Upstox intraday endpoint down) spot stops would switch
        off silently. During the session fall back to the index LTP quote, and tell the
        trader once a day per index when even that fails."""
        if not (time(9, 15) <= now_ist.time() <= fo_close_time(now_ist.date())):
            return
        need = {
            a.underlying
            for a in open_tracked
            if a.status == "OPEN" and (a.invalidation_low or a.invalidation_high)
        } - set(spot_by_sym)
        get_tick = getattr(self.provider, "get_quote_tick", None)
        for sym in sorted(need):
            ltp = 0.0
            if get_tick is not None:
                try:
                    ltp = float((await get_tick(sym)).ltp or 0.0)
                except Exception as exc:
                    logger.warning("Spot quote for %s unavailable: %s", sym, exc)
            if ltp > 0 and math.isfinite(ltp):
                logger.warning("No closed 5m bar today for %s; judging stops on LTP", sym)
                spot_by_sym[sym] = ltp
                continue
            key = (now_ist.date(), sym)
            if key in self._blind_spot_warned:
                continue
            self._blind_spot_warned.add(key)
            try:
                await self.notifier.send_alert(
                    f"EXIT MONITORING BLIND: {sym}",
                    f"No {sym} spot from Upstox (5m bars and quote both failed). Spot "
                    f"stops for open {sym} positions are NOT being checked; watch them "
                    f"manually until data returns.",
                    urgent=True,
                )
            except Exception as exc:
                self._blind_spot_warned.discard(key)
                logger.error("Blind-spot warning for %s not delivered: %s", sym, exc)

    def _tracked_as_positions(
        self, now_ist: datetime, tracker: AdvisoryTracker | None = None
    ) -> list[ActivePosition]:
        """Open tracked advisories as pseudo-positions so caps/locks work in advisory mode."""
        out: list[ActivePosition] = []
        tracker = tracker or self.advisory_tracker
        for a in tracker.get_open_tracked(trading_date=now_ist.date()):
            try:
                out.append(
                    ActivePosition(
                        position_id=f"ADV-{a.advisory_id}",
                        plan_id=f"ADV-{a.advisory_id}",
                        underlying=a.underlying,
                        sector="INDEX" if a.underlying in INDEX_SYMBOLS else a.underlying,
                        is_index=a.underlying in INDEX_SYMBOLS,
                        action=TradeAction(a.action),
                        direction=PositionDirection(a.direction),
                        lots=max(1, a.approved_lots),
                        max_loss_cap_inr=max(1.0, a.max_loss_cap_inr),
                        margin_used_inr=a.estimated_margin_inr,
                        opened_at=a.created_at,
                        product="NRML" if a.product == "NRML" else "MIS",
                        book=book_of(a.strategy) if a.strategy else "",
                        legs=self._tracked_legs(a),
                    )
                )
            except ValueError:
                continue
        return out

    @staticmethod
    def _tracked_legs(a) -> list[PositionLeg]:
        """Legs of a tracked advisory as filled at the alert's touch (crash-cap stress)."""
        if a.expiry is None:
            return []
        out: list[PositionLeg] = []
        for leg in a.legs:
            try:
                side = OrderSide(leg["side"])
                px = float(leg.get("ask" if side == OrderSide.BUY else "bid") or 0.0)
                out.append(
                    PositionLeg(
                        symbol=leg["symbol"],
                        underlying=a.underlying,
                        expiry=a.expiry,
                        strike=float(leg["strike"]),
                        option_type=OptionType(leg["option_type"]),
                        side=side,
                        lot_size=int(leg.get("lot_size") or 1),
                        lots=max(1, a.approved_lots),
                        ratio=int(leg.get("ratio", 1) or 1),
                        avg_entry_price=max(0.0, px),
                    )
                )
            except (KeyError, TypeError, ValueError):
                return []  # incomplete legs: fall back to the max-loss cap
        return out

    @staticmethod
    def _entry_credit(plan) -> float | None:
        """Per-unit credit a market-order entry would collect (sell at bid, buy at ask)."""
        if plan.action not in {
            TradeAction.CREDIT_SPREAD,
            TradeAction.IRON_CONDOR,
            TradeAction.IRON_FLY,
        } and getattr(plan, "naked_risk_per_unit", None) is None:
            return None
        credit = 0.0
        for leg in plan.legs:
            bid = leg.bid if leg.bid is not None and leg.bid > 0 else leg.reference_price
            ask = leg.ask if leg.ask is not None and leg.ask > 0 else leg.reference_price
            credit += (bid if leg.side.value == "SELL" else -ask) * leg.ratio
        return round(credit, 2) if credit > 0 else None

    def _rehydrate_rules_memory(self, now_ist: datetime) -> None:
        """After a restart, rebuild today's one-shot / stopped-out memory from the tracker."""
        assert self.rules_engine is not None
        if self.rules_engine._day == now_ist.date():
            return
        self.rules_engine._roll_day(now_ist)
        for a in self.advisory_tracker.get_day_history(now_ist.date()):
            if a.strategy:
                self.rules_engine.record_fired(a.underlying, a.strategy)
        # stops by EXIT date: a positional trade opened earlier and stopped today counts
        for a in self.advisory_tracker.get_stops_on(now_ist.date()):
            if a.strategy:
                self.rules_engine.record_stop(a.underlying, a.strategy, a.direction)

    @staticmethod
    def _delta_pnl_at_levels(
        advisory: StrategyAdvisory, spot: float, lots: int
    ) -> tuple[float | None, float | None]:
        """First-order money P&L if spot jumps to the stop / target today: net leg delta x
        spot move x quantity, minus the bid-ask paid on entry. Directional structures only."""
        legs = advisory.legs
        nd = net_delta_per_unit(legs) if legs else None
        qty = legs_quantity(legs, lots)
        if nd is None or qty <= 0 or spot <= 0 or advisory.direction == "NEUTRAL":
            return None, None
        cash = entry_cash_per_unit(legs)
        mid = -sum(
            (1 if leg["side"] == "BUY" else -1)
            * (float(leg.get("bid") or 0) + float(leg.get("ask") or 0))
            / 2
            * int(leg.get("ratio", 1) or 1)
            for leg in legs
        )
        slip = (cash - mid) if cash is not None else 0.0  # <= 0: half the spread, each leg
        stop = advisory.invalidation_low if advisory.direction == "BULLISH" else (
            advisory.invalidation_high
        )
        tgt = advisory.target_price

        def at(level: float | None) -> float | None:
            if level is None:
                return None
            # exit also crosses the spread, so pay the entry slippage twice
            return round((nd * (level - spot) + 2 * slip) * qty, 0)

        return at(stop), at(tgt)

    @staticmethod
    def _exit_plan_text(intent) -> str:
        if intent.structure == "short_strangle":
            return (
                f"NAKED: right after entry place a stop-loss buy order on each leg at the broker, "
                f"at about {1 + (intent.premium_stop_mult or 0):g}x that leg's sale price (this "
                f"alert's stop is checked every few minutes, too slow for a gap). Exit when cost "
                f"to close reaches {1 + (intent.premium_stop_mult or 0):g}x the credit; otherwise "
                f"flatten at the open on expiry day."
            )
        if intent.holding == "swing" and intent.premium_target_pct is not None:
            when = (
                "at the open on expiry day"
                if intent.exit_days_before_expiry <= 0
                else f"at 15:00, {intent.exit_days_before_expiry} day(s) before expiry"
            )
            return (
                f"Book at {intent.premium_target_pct:.0%} of credit, or exit if spot crosses a "
                f"short strike / loss hits {intent.premium_stop_mult}x credit; otherwise flatten "
                f"{when} (max hold {intent.max_hold_days} sessions)."
            )
        if intent.holding == "swing":
            target_txt = "target on spot" if intent.target is not None else "no fixed target"
            return (
                f"Stop judged on the 15:15 close; {target_txt}; max hold "
                f"{intent.max_hold_days} sessions; flatten the session before expiry."
            )
        if intent.strategy == "RANGE_FADE":
            return (
                "Mean-reversion: target session TWAP; stop beyond the session extreme; "
                "flat by 15:10."
            )
        return "Stop/target on spot (>= 2R); flat by 15:10 IST."

    def _advisory_from(self, rp, verdict: RiskVerdict, now_ist: datetime) -> StrategyAdvisory:
        """Advisory card for an approved rules proposal (live alerts and shadow books)."""
        it = rp.intent
        product = "NRML" if it.holding == "swing" else "MIS"
        plan = rp.plan
        lot = plan.legs[0].lot_size if plan.legs else 0
        advisory = StrategyAdvisory(
            timestamp=now_ist,
            regime=it.strategy,
            underlying=plan.underlying,
            should_trade=True,
            verdict_label="TAKE_TRADE",
            action=plan.action.value,
            direction=plan.direction.value,
            legs_summary=[
                f"{leg.side.value} {leg.symbol} @ {leg.reference_price:.2f}"
                for leg in plan.legs
            ],
            approved_lots=verdict.approved_lots,
            total_quantity=verdict.approved_lots * lot,
            position_size_scale=plan.position_size_scale,
            max_loss_cap_inr=verdict.max_loss_cap_inr,
            estimated_margin_inr=verdict.estimated_margin_inr,
            computed_rr=verdict.computed_rr,
            invalidation_low=plan.invalidation_price_low,
            invalidation_high=plan.invalidation_price_high,
            target_price=plan.target_underlying_price,
            initial_thesis=it.reason,
            counter_argument=(
                "All 4 checks passed (event, MTF trend, OI wall room, repeat failure)"
            ),
            risk_flags=[w for w in verdict.warnings if w.startswith(("MIN_LOT", "NAKED"))],
            final_decision_rationale=f"Rules playbook {it.strategy}",
            product=product,
            strategy=it.strategy,
            expiry=plan.legs[0].expiry.isoformat() if plan.legs else None,
            exit_plan=self._exit_plan_text(it),
            max_hold_days=it.max_hold_days if it.holding == "swing" else None,
            exit_days_before_expiry=it.exit_days_before_expiry,
            legs=[
                {
                    "symbol": leg.symbol,
                    "side": leg.side.value,
                    "option_type": leg.option_type.value,
                    "strike": leg.strike,
                    "bid": leg.bid,
                    "ask": leg.ask,
                    "ratio": leg.ratio,
                    "lot_size": leg.lot_size,
                    "delta": leg.delta,
                }
                for leg in plan.legs
            ],
            entry_credit=self._entry_credit(plan),
            premium_target_pct=it.premium_target_pct,
            premium_stop_mult=it.premium_stop_mult,
        )
        stop_pnl, target_pnl = self._delta_pnl_at_levels(
            advisory, rp.context.spot, verdict.approved_lots
        )
        advisory = advisory.model_copy(
            update={"est_pnl_at_stop_inr": stop_pnl, "est_pnl_at_target_inr": target_pnl}
        )
        return advisory

    async def _run_rules_cycle(self, now_ist: datetime) -> CycleResult:
        """Deterministic playbook cycle: rules -> checklist -> RiskGate -> Telegram advisory."""
        assert self.rules_engine is not None
        notes: list[str] = []
        self._rehydrate_rules_memory(now_ist)
        daily_state = self.risk_store.load_daily_state(now_ist.date())
        positions = self.risk_store.get_open_positions() + self._tracked_as_positions(now_ist)
        proposals = await self.rules_engine.propose(now_ist, self.config.runtime.rules_symbols)
        advisories: list[StrategyAdvisory] = []
        last_verdict: RiskVerdict | None = None
        for rp in proposals:
            it = rp.intent
            product = "NRML" if it.holding == "swing" else "MIS"
            if any(
                p.underlying == it.underlying and p.product == product and p.book == it.book
                for p in positions
            ):
                continue
            if rp.violations:
                notes.append(f"{it.underlying} {it.strategy} blocked: {'; '.join(rp.violations)}")
                continue
            if rp.plan is None:
                notes.append(f"{it.underlying} {it.strategy}: no liquid legs for structure")
                continue
            verdict = self.risk_gate.evaluate_entry(
                plan=rp.plan,
                account=self._get_account_snapshot(now_ist, positions),
                state=daily_state,
                active_positions=positions,
                now_ist=now_ist,
            )
            last_verdict = verdict
            if not verdict.approved:
                reasons = "; ".join(verdict.reasons)
                notes.append(f"{it.underlying} {it.strategy} risk gate: {reasons}")
                continue
            advisory = self._advisory_from(rp, verdict, now_ist)
            cutoff = self.config.runtime.positional_entry_send_cutoff_ist
            if product == "NRML" and cutoff:
                ch, cm = (int(x) for x in cutoff.split(":"))
                wall = self.wall_clock().astimezone(IST)
                if wall.time() >= time(ch, cm):
                    logger.warning(
                        "Suppressed %s %s entry alert: %s IST is past the %s send cutoff",
                        it.underlying, it.strategy, wall.strftime("%H:%M:%S"), cutoff,
                    )
                    notes.append(
                        f"{it.underlying} {it.strategy}: entry alert suppressed "
                        f"(past {cutoff} cutoff)"
                    )
                    continue
            adv_id = self.advisory_tracker.record_advisory(
                advisory,
                entry_spot=rp.context.spot,
                auto_track=self.config.runtime.auto_track_advisories,
                pending_delivery=True,
            )
            advisory.advisory_id = adv_id
            self.rules_engine.record_fired(it.underlying, it.strategy)
            try:
                await self.notifier.send_strategy_advisory(advisory)
            except Exception as exc:
                # A timeout may mean Telegram accepted the entry. Do not resend blindly,
                # release its risk reservation, or send more entries in this cycle.
                logger.error(
                    "Failed to deliver %s %s advisory: %s", it.underlying, it.strategy, exc
                )
                notes.append(f"{it.underlying} {it.strategy}: Telegram delivery failed")
                break
            self.advisory_tracker.mark_entry_delivered(adv_id)
            positions = positions + [
                p for p in self._tracked_as_positions(now_ist) if p.plan_id == f"ADV-{adv_id}"
            ]
            advisories.append(advisory)
        return CycleResult(
            timestamp=now_ist, risk_verdict=last_verdict, advisories=advisories, notes=notes
        )

    def _build_desk_context(
        self,
        now_ist: datetime,
        scan_report: Any,
    ) -> dict[str, Any]:
        """Build session-phase, Nifty heavyweight matrix, and rolling post-trade scorecard."""
        cur_min = now_ist.hour * 60 + now_ist.minute
        mins_to_close = max(0, (15 * 60 + 30) - cur_min)
        sq_h, sq_m = (int(x) for x in self.config.risk.auto_squareoff_ist.split(":"))
        mins_to_sq = max(0, (sq_h * 60 + sq_m) - cur_min)

        if cur_min < 9 * 60 + 30:
            phase = "OPENING_VOLATILITY"
        elif cur_min < 11 * 60:
            phase = "MORNING_EXPANSION"
        elif cur_min < 13 * 60 + 15:
            phase = "MIDDAY_THETA_CHOP"
        elif cur_min < 14 * 60 + 45:
            phase = "AFTERNOON_TREND"
        else:
            phase = "CLOSING_WINDOW"

        expiry_nearby = any(b.dte <= 1 for b in scan_report.shortlisted if b.universe_item.is_index)

        radar_by_sym = {r.symbol: r for r in scan_report.universe_radar}
        heavyweights: list[dict[str, Any]] = []
        bull_hw = 0
        bear_hw = 0
        for sym in INDEX_HEAVYWEIGHTS:
            row = radar_by_sym.get(sym)
            if row is None:
                continue
            if row.intraday_change_pct > 0.15:
                bull_hw += 1
            elif row.intraday_change_pct < -0.15:
                bear_hw += 1
            heavyweights.append(
                {
                    "symbol": sym,
                    "chg_pct": round(row.intraday_change_pct, 2),
                    "alignment": row.mtf_alignment,
                    "vwap_atr": row.vwap_distance_atr,
                    "rvol": row.rvol,
                }
            )

        scorecard = self.advisory_tracker.get_recent_scorecard(
            as_of_date=now_ist.date(), lookback_days=10
        )

        return {
            "session_phase": {
                "as_of_ist": now_ist.isoformat(),
                "time_ist": now_ist.strftime("%H:%M"),
                "phase": phase,
                "minutes_to_close": mins_to_close,
                "minutes_to_squareoff": mins_to_sq,
                "is_index_expiry_nearby": expiry_nearby,
            },
            "nifty_heavyweight_matrix": {
                "bullish_count": bull_hw,
                "bearish_count": bear_hw,
                "components": heavyweights,
            },
            "advisory_scorecard_10d": scorecard,
        }

    async def run_decision_cycle(
        self,
        now_ist: datetime,
        render_charts: bool = True,
    ) -> CycleResult:
        """Run one full Scan -> AI #1 Proposal -> AI #2 Critique -> AI #1 Final -> Telegram."""
        notes: list[str] = []
        if self.paused_entries:
            notes.append("Advisory cycles paused by operator")
            return CycleResult(timestamp=now_ist, notes=notes)
        if not await self._refresh_advisory_marks(now_ist):
            return CycleResult(
                timestamp=now_ist,
                notes=[
                    "Entry blocked: unresolved entry/exit or missing executable advisory marks; "
                    "check broker positions and /status."
                ],
            )
        if self.rules_engine is not None:
            result = await self._run_rules_cycle(now_ist)
            if self.shadow is not None:
                # after the live alerts went out, on the same cached market data
                try:
                    result.notes.extend(await self.shadow.run_cycle(now_ist))
                except Exception as exc:
                    logger.warning("Shadow cycle failed: %s", exc)
            return result

        scan_report = await self.scanner.run_scan(as_of=now_ist, render_charts=render_charts)
        briefs_by_sym = {b.universe_item.symbol: b for b in scan_report.shortlisted}
        daily_state = self.risk_store.load_daily_state(now_ist.date())
        open_positions = self.risk_store.get_open_positions() + self._tracked_as_positions(now_ist)

        toolbox = (
            ResearchToolbox(
                scanner=self.scanner,
                config=self.config,
                scan_report=scan_report,
                as_of=now_ist,
            )
            if self.enable_research_tools
            else None
        )

        session_history = self._get_session_history(now_ist.date())
        flow_velocity = self._update_and_compute_flow_velocity(now_ist, briefs_by_sym)
        desk_context = self._build_desk_context(now_ist, scan_report)
        live_context_dict: dict[str, Any] = {}
        if self.context_fetcher is not None and self.config.runtime.enable_live_context:
            try:
                ctx = await self.context_fetcher.fetch(
                    now_ist=now_ist,
                    symbols=list(briefs_by_sym.keys()),
                )
                live_context_dict = ctx.model_dump(mode="json")
            except Exception:
                live_context_dict = {}

        decision = await self.graph.run_cycle(
            scan_report=scan_report,
            active_positions=open_positions,
            daily_state=daily_state,
            lessons=[],
            now_ist=now_ist,
            research_toolbox=toolbox,
            session_history=session_history,
            live_context=live_context_dict,
            flow_velocity=flow_velocity,
            desk_context=desk_context,
        )
        if toolbox is not None:
            briefs_by_sym.update(toolbox.discovered_briefs)

        spot_prices = {
            sym: round(b.structure.spot_price, 2) for sym, b in list(briefs_by_sym.items())[:8]
        }
        regime = decision.screener.market_regime.value

        raw_proposals = decision.proposals or (
            [decision.proposal] if decision.proposal is not None else []
        )
        initial_proposals = [
            p for p in raw_proposals if p.should_trade and p.action != TradeAction.NO_TRADE
        ]
        if not initial_proposals:
            self._record_session_memory(now_ist, regime, spot_prices, decision, [])
            return CycleResult(timestamp=now_ist, decision=decision, notes=notes)

        plans = decision.trade_plans or (
            [decision.trade_plan] if decision.trade_plan is not None else []
        )
        plans_by_sym = {p.underlying: p for p in plans}
        critiques = decision.critiques or (
            [decision.critique] if decision.critique is not None else []
        )
        final_decisions = decision.final_decisions or (
            [decision.final_decision] if decision.final_decision is not None else []
        )

        advisories: list[StrategyAdvisory] = []
        last_verdict: RiskVerdict | None = None

        for idx, prop in enumerate(initial_proposals):
            critique = critiques[idx] if idx < len(critiques) else None
            final_dec = final_decisions[idx] if idx < len(final_decisions) else None
            brief = briefs_by_sym.get(prop.underlying)
            chart_path = ""
            plan = plans_by_sym.get(prop.underlying)

            if plan is None:
                advisory = StrategyAdvisory(
                    timestamp=now_ist,
                    regime=regime,
                    underlying=prop.underlying,
                    should_trade=False,
                    verdict_label="NO_TRADE_AFTER_DEBATE",
                    action=prop.action.value,
                    direction=prop.direction.value,
                    legs_summary=[f"{leg.side.value} {leg.symbol}" for leg in prop.legs],
                    invalidation_low=prop.invalidation_price_low,
                    invalidation_high=prop.invalidation_price_high,
                    target_price=prop.target_underlying_price,
                    initial_thesis=prop.thesis,
                    counter_argument=critique.counter_thesis if critique else "",
                    risk_flags=list(critique.risk_flags) if critique else [],
                    final_decision_rationale=(
                        final_dec.final_rationale
                        if final_dec and final_dec.final_rationale
                        else decision.status_reason
                    ),
                    rebuttal=final_dec.counter_argument_rebuttal if final_dec else "",
                    chart_path=chart_path,
                )
                await self.notifier.send_strategy_advisory(advisory)
                self.advisory_tracker.record_advisory(
                    advisory,
                    entry_spot=brief.structure.spot_price if brief else 0.0,
                    auto_track=False,
                )
                advisories.append(advisory)
                continue

            if brief is not None:
                plan, level_notes = enforce_plan_levels(
                    plan,
                    spot=brief.structure.spot_price,
                    atr_15m=brief.structure.atr_15m,
                    min_stop_atr_mult=self.config.risk.min_stop_atr_mult,
                    min_target_r=self.config.risk.min_target_r,
                )
                notes.extend(level_notes)
            account = self._get_account_snapshot(now_ist, open_positions)
            open_adv_syms = {
                a.underlying
                for a in self.advisory_tracker.get_open_tracked(trading_date=now_ist.date())
            }
            verdict = self.risk_gate.evaluate_entry(
                plan=plan,
                account=account,
                state=daily_state,
                active_positions=open_positions,
                now_ist=now_ist,
                pending_symbols=open_adv_syms,
            )
            last_verdict = verdict

            lot_size = plan.legs[0].lot_size if plan.legs else 0
            legs_summary = [
                f"{leg.side.value} {leg.symbol} @ {leg.reference_price:.2f}" for leg in plan.legs
            ]
            if verdict.approved:
                advisory = StrategyAdvisory(
                    timestamp=now_ist,
                    regime=regime,
                    underlying=plan.underlying,
                    should_trade=True,
                    verdict_label="TAKE_TRADE",
                    action=plan.action.value,
                    direction=plan.direction.value,
                    legs_summary=legs_summary,
                    approved_lots=verdict.approved_lots,
                    total_quantity=verdict.approved_lots * lot_size,
                    position_size_scale=plan.position_size_scale,
                    max_loss_cap_inr=verdict.max_loss_cap_inr,
                    estimated_margin_inr=verdict.estimated_margin_inr,
                    computed_rr=verdict.computed_rr,
                    invalidation_low=plan.invalidation_price_low,
                    invalidation_high=plan.invalidation_price_high,
                    target_price=plan.target_underlying_price,
                    initial_thesis=plan.thesis,
                    counter_argument=critique.counter_thesis if critique else "",
                    risk_flags=list(critique.risk_flags) if critique else [],
                    final_decision_rationale=(
                        final_dec.final_rationale
                        if final_dec and final_dec.final_rationale
                        else plan.final_decision_notes
                    ),
                    rebuttal=final_dec.counter_argument_rebuttal if final_dec else "",
                    chart_path=chart_path,
                    product=plan.product,
                    expiry=plan.legs[0].expiry.isoformat() if plan.legs else None,
                    legs=[leg.model_dump(mode="json") for leg in plan.legs],
                )
            else:
                notes.extend(verdict.reasons)
                advisory = StrategyAdvisory(
                    timestamp=now_ist,
                    regime=regime,
                    underlying=plan.underlying,
                    should_trade=False,
                    verdict_label="NO_TRADE_RISK_GATE",
                    action=plan.action.value,
                    direction=plan.direction.value,
                    legs_summary=legs_summary,
                    position_size_scale=plan.position_size_scale,
                    computed_rr=verdict.computed_rr,
                    invalidation_low=plan.invalidation_price_low,
                    invalidation_high=plan.invalidation_price_high,
                    target_price=plan.target_underlying_price,
                    initial_thesis=plan.thesis,
                    counter_argument=critique.counter_thesis if critique else "",
                    risk_flags=list(critique.risk_flags) if critique else [],
                    final_decision_rationale=(
                        final_dec.final_rationale
                        if final_dec and final_dec.final_rationale
                        else plan.final_decision_notes
                    ),
                    rebuttal=final_dec.counter_argument_rebuttal if final_dec else "",
                    risk_gate_reasons=list(verdict.reasons),
                    chart_path=chart_path,
                )
            adv_id = self.advisory_tracker.record_advisory(
                advisory,
                entry_spot=brief.structure.spot_price if brief else 0.0,
                auto_track=self.config.runtime.auto_track_advisories,
                pending_delivery=True,
            )
            advisory.advisory_id = adv_id
            try:
                await self.notifier.send_strategy_advisory(advisory)
            except Exception as exc:
                logger.error("Entry delivery uncertain for advisory #%s: %s", adv_id, exc)
                notes.append(f"Advisory #{adv_id}: delivery uncertain; check broker and /status")
                break
            self.advisory_tracker.mark_entry_delivered(adv_id)
            open_positions = self.risk_store.get_open_positions() + self._tracked_as_positions(
                now_ist
            )
            advisories.append(advisory)

        self._record_session_memory(now_ist, regime, spot_prices, decision, advisories)
        return CycleResult(
            timestamp=now_ist,
            decision=decision,
            risk_verdict=last_verdict,
            advisories=advisories,
            notes=notes,
        )
