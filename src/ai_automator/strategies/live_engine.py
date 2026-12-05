"""Live/replay adapter: run the deterministic playbook against any ``MarketDataProvider``.

Uses exactly the same ``build_context`` -> ``generate_intents`` -> ``build_plan_from_intent``
path as the backtester, so live advisories are the strategies that were tested.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from ai_automator.backtest.engine import INDEX_SYMBOLS, build_plan_from_intent
from ai_automator.config import LiquidityConfig
from ai_automator.data.provider import MarketDataProvider
from ai_automator.execution_models import TradePlan
from ai_automator.strategies.features import MarketContext, build_context
from ai_automator.strategies.playbook import (
    DayMemory,
    EventWindow,
    PlaybookParams,
    TradeIntent,
    generate_intents,
)

_TF_MIN = {"5m": 5, "15m": 15, "1h": 60}

logger = logging.getLogger(__name__)


@dataclass
class RulesProposal:
    intent: TradeIntent
    plan: TradePlan | None
    violations: list[str]
    context: MarketContext


def _closed_only(df: pd.DataFrame, tf: str, now: datetime) -> pd.DataFrame:
    """Drop a still-forming bar if the provider returns one (live feeds usually do)."""
    if df.empty:
        return df
    if tf == "1d":
        return df[df.index.date < pd.Timestamp(now).date()]
    closes = df.index + pd.Timedelta(minutes=_TF_MIN[tf])
    return df[closes <= pd.Timestamp(now)]


def chain_to_frame(snapshots: list) -> pd.DataFrame:
    rows = []
    for snap in snapshots:
        for c in snap.contracts:
            rows.append(
                {
                    "contract_symbol": c.symbol,
                    "expiry": c.expiry.isoformat(),
                    "strike": c.strike,
                    "option_type": c.option_type.value,
                    "ltp": c.ltp,
                    "bid": c.bid,
                    "ask": c.ask,
                    "oi": c.oi,
                    "volume": c.volume,
                    "iv": c.iv,
                    "delta": c.delta,
                    "lot_size": c.lot_size,
                    "spot_price": snap.spot_price,
                }
            )
    return pd.DataFrame(rows)


class RulesDecisionEngine:
    """Stateful per-day wrapper: remembers failed setups (checklist C4) and one-shot strategies."""

    def __init__(
        self,
        provider: MarketDataProvider,
        params: PlaybookParams | None = None,
        events: list[EventWindow] | None = None,
        liquidity: LiquidityConfig | None = None,
    ) -> None:
        self.provider = provider
        self.params = params or PlaybookParams()
        self.events = events or []
        self.liquidity = liquidity or LiquidityConfig()
        self._day: date | None = None
        self.memory = DayMemory()
        self.last_inputs: list[tuple[MarketContext, pd.DataFrame]] = []
        self.last_inputs_at: datetime | None = None

    def _roll_day(self, now: datetime) -> None:
        if self._day != now.date():
            self._day = now.date()
            self.memory = DayMemory()

    def record_stop(self, symbol: str, strategy: str, direction: str) -> None:
        self.memory.stopped.add((symbol, strategy, direction))

    def record_fired(self, symbol: str, strategy: str) -> None:
        key = (symbol, strategy)
        self.memory.fired[key] = self.memory.fired.get(key, 0) + 1

    async def _benchmark_change(self, now: datetime) -> float | None:
        d5 = await self.provider.get_candles("NIFTY", "5m", limit=5, as_of=now)
        d1 = await self.provider.get_candles("NIFTY", "1d", limit=5, as_of=now)
        d5 = _closed_only(d5, "5m", now) if not d5.empty else d5
        d1 = _closed_only(d1, "1d", now) if not d1.empty else d1
        if d5.empty or d1.empty:
            return None
        prev = float(d1["close"].iloc[-1])
        return (float(d5["close"].iloc[-1]) - prev) / prev * 100.0 if prev else None

    async def _context(
        self, symbol: str, now: datetime, benchmark: float | None = None
    ) -> tuple[MarketContext | None, pd.DataFrame]:
        frames = {}
        for tf, limit in (("5m", 400), ("15m", 400), ("1h", 200), ("1d", 300)):
            df = await self.provider.get_candles(symbol, tf, limit=limit, as_of=now)
            frames[tf] = _closed_only(df, tf, now) if not df.empty else df
        expiries = [
            e
            for e in await self.provider.get_available_expiries(symbol, as_of=now)
            if e > now.date()
        ]
        snaps = []
        for exp in self._expiries_to_fetch(sorted(expiries), now, self._min_dtes()):
            snap = await self.provider.get_option_chain(symbol, exp, as_of=now)
            if snap is not None:
                snaps.append(snap)
        chain = chain_to_frame(snaps)
        is_index = symbol in INDEX_SYMBOLS
        ctx = build_context(
            symbol,
            now,
            frames["5m"],
            frames["15m"],
            frames["1h"],
            frames["1d"],
            chain,
            is_index=is_index,
            benchmark_change_pct=None if is_index else benchmark,
        )
        return ctx, chain

    def _min_dtes(self) -> tuple[int, ...]:
        """Minimum days-to-expiry the positional strategies select (the backtest sees every
        listed expiry, so live must fetch the first expiry at or beyond each of these)."""
        p = self.params
        return tuple(
            sorted(
                {
                    7,
                    25,
                    p.pp_dte[0],
                    p.tp_dte[0],
                    p.bc_dte[0],
                    p.mc_dte[0],
                    max(p.st_expiry_min_dte, p.st_min_dte),
                }
            )
        )

    @staticmethod
    def _expiries_to_fetch(
        expiries: list[date], now: datetime, min_dtes: tuple[int, ...] = (7, 10, 25)
    ) -> list[date]:
        """Nearest two always; near the close also the first expiry at/after each positional
        minimum DTE (PANIC_PUT >=7d, SWING_TREND >=10d, MONTHLY_CONDOR >=25d)."""
        picks = list(expiries[:2])
        if now.hour * 60 + now.minute >= 14 * 60 + 30:
            for lo in min_dtes:
                nxt = next((e for e in expiries if (e - now.date()).days >= lo), None)
                if nxt is not None and nxt not in picks:
                    picks.append(nxt)
        return sorted(picks)

    async def propose(self, now: datetime, symbols: list[str]) -> list[RulesProposal]:
        self._roll_day(now)
        out: list[RulesProposal] = []
        # the cycle's market inputs, kept so shadow books can be scored on the same data
        self.last_inputs: list[tuple[MarketContext, pd.DataFrame]] = []
        self.last_inputs_at: datetime | None = now
        try:
            benchmark = await self._benchmark_change(now)
        except Exception as exc:
            logger.warning("Benchmark change unavailable: %s", exc)
            benchmark = None
        for sym in symbols:
            try:
                ctx, chain = await self._context(sym, now, benchmark)
            except Exception as exc:
                logger.warning("Rules context for %s failed: %s", sym, exc)
                continue
            if ctx is None or chain.empty:
                logger.info(
                    "%s: no context (%s)", sym, "no option chain" if ctx else "no closed bars today"
                )
                continue
            self.last_inputs.append((ctx, chain))
            out.extend(self.proposals_for(ctx, chain, now, self.params, self.memory))
        return out

    def proposals_for(
        self,
        ctx: MarketContext,
        chain: pd.DataFrame,
        now: datetime,
        params: PlaybookParams,
        memory: DayMemory,
        liquidity: LiquidityConfig | None = None,
    ) -> list[RulesProposal]:
        """Playbook intents for one symbol's context, with plans and leg liquidity checks.
        ``liquidity`` overrides the engine's checks (a shadow book's own spread cap)."""
        out: list[RulesProposal] = []
        for intent, violations in generate_intents(ctx, memory, params, self.events):
            plan = None
            if not violations:
                plan = build_plan_from_intent(intent, chain, pd.Timestamp(now))
                if plan is not None:
                    # Validate the selected hedge legs, not merely ATM liquidity. Keep
                    # selection and strategy rules unchanged; an unsafe basket is rejected.
                    liq = liquidity or self.liquidity
                    for leg in plan.legs:
                        rows = chain[chain["contract_symbol"] == leg.symbol]
                        mid = (leg.bid + leg.ask) / 2
                        lot = max(1, leg.lot_size)
                        if (
                            rows.empty
                            or leg.bid <= 0
                            or leg.ask < leg.bid
                            or mid <= 0
                            or (leg.ask - leg.bid) / mid * 100 > liq.max_bid_ask_spread_pct
                            or int(rows.iloc[0]["oi"]) < liq.min_leg_oi_lots * lot
                            or int(rows.iloc[0]["volume"]) < liq.min_leg_volume_lots * lot
                        ):
                            violations.append(f"Selected leg {leg.symbol} fails liquidity checks")
                    plan = plan.model_copy(
                        update={
                            "product": "NRML" if intent.holding == "swing" else "MIS",
                            "book": intent.book,
                        }
                    )
            out.append(RulesProposal(intent, plan, violations, ctx))
        return out


def events_from_calendar(calendar) -> list[EventWindow]:
    """Convert EventCalendar entries into checklist event windows (IST)."""
    out: list[EventWindow] = []
    for ev in getattr(calendar, "_events", []) or []:
        try:
            when = datetime.fromisoformat(f"{ev.date.isoformat()}T{ev.time_ist}:00+05:30")
        except (ValueError, AttributeError):
            continue
        sev = getattr(ev.severity, "value", ev.severity)
        out.append(EventWindow(when=when, scope=str(ev.scope).upper(), severity=str(sev)))
    return out
