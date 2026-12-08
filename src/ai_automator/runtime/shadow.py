"""Shadow books: forward evidence for strategies that are not live, at no risk.

Each book is a strategy set (optionally with PlaybookParams overrides) scored on the live
daemon's own market data with the live entry and exit rules:

* entries: after each live decision cycle, the cycle's cached contexts and option chains go
  through the same playbook -> checklist -> leg liquidity -> RiskGate path as live alerts
  (``RulesDecisionEngine.proposals_for`` / ``RiskGate.evaluate_entry``), sized against the
  book's own open trades. Nothing is sent and no live state is read or written beyond the
  account snapshot the gate needs.
* exits: every live exit check also runs ``AdvisoryTracker.evaluate_live_alerts`` on each
  book's open trades (spot stops, premium target/stop, time exits) with live leg quotes;
  a triggered exit is closed at once at the quoted bid/ask (``est_pnl_inr``, before charges).

Each book has its own SQLite file (``<shadow_dir>/<NAME>.db``): the ``tracked_advisories``
table holds its trades, ``shadow_signals`` every signal and why it was or was not taken.
A failure here is logged and never stops the live cycle.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ai_automator.config import LiquidityConfig
from ai_automator.execution_models import DailyRiskState
from ai_automator.runtime.advisory_tracker import AdvisoryTracker, TrackedAdvisory
from ai_automator.strategies.playbook import DayMemory, PlaybookParams

if TYPE_CHECKING:
    from ai_automator.config import ShadowBookConfig
    from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
    from ai_automator.strategies.features import MarketContext
    from ai_automator.strategies.playbook import TradeIntent

logger = logging.getLogger(__name__)


class ShadowTracker(AdvisoryTracker):
    """An AdvisoryTracker in its own file, plus a log of every signal the book produced."""

    def _init_schema(self) -> None:
        super()._init_schema()
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS shadow_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    trading_date TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    status TEXT NOT NULL,  -- OPENED | BLOCKED | NO_PLAN | GATE
                    reason TEXT NOT NULL DEFAULT '',
                    advisory_id INTEGER,
                    spot REAL,
                    dte INTEGER,
                    atm_iv REAL,
                    d_trend INTEGER,
                    same_as_live INTEGER  -- OPENED only: the live book holds the same legs
                )"""
            )

    def record_signal(
        self,
        now: datetime,
        ctx: MarketContext,
        intent: TradeIntent,
        status: str,
        reason: str = "",
        advisory_id: int | None = None,
        same_as_live: bool | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO shadow_signals (ts, trading_date, underlying, strategy,
                   direction, status, reason, advisory_id, spot, dte, atm_iv, d_trend,
                   same_as_live) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    now.isoformat(),
                    now.date().isoformat(),
                    intent.underlying,
                    intent.strategy,
                    str(getattr(intent.direction, "value", intent.direction)),
                    status,
                    reason,
                    advisory_id,
                    ctx.spot,
                    ctx.dte,
                    ctx.atm_iv,
                    ctx.d_trend,
                    None if same_as_live is None else int(same_as_live),
                ),
            )

    def settle_exits(self, now: datetime) -> list[TrackedAdvisory]:
        """Close every requested exit at its alert-time quotes (no operator in the loop)."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tracked_advisories WHERE status = 'EXIT_REQUESTED'"
            ).fetchall()
            conn.execute(
                """UPDATE tracked_advisories SET status = 'CLOSED',
                   closed_at = COALESCE(exit_requested_at, ?),
                   outcome = CASE WHEN est_pnl_inr IS NULL THEN 'UNKNOWN'
                                  WHEN est_pnl_inr > 0 THEN 'WIN'
                                  WHEN est_pnl_inr < 0 THEN 'LOSS' ELSE 'FLAT' END
                   WHERE status = 'EXIT_REQUESTED'""",
                (now.isoformat(),),
            )
            conn.execute("UPDATE advisory_alert_outbox SET delivered = 1 WHERE delivered = 0")
        return [self._row_to_model(r) for r in rows]


@dataclass
class ShadowBook:
    name: str
    params: PlaybookParams
    tracker: ShadowTracker
    symbols: tuple[str, ...] | None = None  # None = the live rules_symbols
    liquidity: LiquidityConfig | None = None  # None = the live leg checks
    memory: DayMemory = field(default_factory=DayMemory)
    day: date | None = None

    def roll_day(self, now: datetime) -> None:
        """Today's one-shot and stopped-out memory, rebuilt from the book's own trades."""
        if self.day == now.date():
            return
        self.day = now.date()
        self.memory = DayMemory()
        for a in self.tracker.get_day_history(now.date()):
            if a.strategy:
                key = (a.underlying, a.strategy)
                self.memory.fired[key] = self.memory.fired.get(key, 0) + 1
        for a in self.tracker.get_stops_on(now.date()):
            if a.strategy:
                self.memory.stopped.add((a.underlying, a.strategy, a.direction))


class ShadowRunner:
    def __init__(
        self,
        orch: TradingEngineOrchestrator,
        books: list[ShadowBookConfig],
        shadow_dir: str | Path,
        base_params: PlaybookParams,
    ) -> None:
        self.orch = orch
        root = Path(shadow_dir)
        live_liq = getattr(orch.rules_engine, "liquidity", None) or LiquidityConfig()
        self.books: list[ShadowBook] = []
        for b in books:
            # a corrupt or unwritable book file must not stop the live daemon starting
            try:
                self.books.append(
                    ShadowBook(
                        name=b.name,
                        params=replace(base_params, enabled=tuple(b.strategies), **b.params),
                        tracker=ShadowTracker(root / f"{b.name}.db"),
                        symbols=tuple(s.upper() for s in b.symbols) if b.symbols else None,
                        liquidity=(
                            live_liq.model_copy(update={"max_bid_ask_spread_pct": b.max_spread_pct})
                            if b.max_spread_pct
                            else None
                        ),
                    )
                )
            except Exception as exc:
                logger.error("Shadow book %s disabled: %s", b.name, exc)

    async def run_cycle(self, now: datetime) -> list[str]:
        """Score this cycle's rules inputs for every book; return notes on entries. Live
        symbols reuse the live cycle's cached data; shadow-only symbols are fetched here,
        after the live alerts went out."""
        engine = self.orch.rules_engine
        if engine is None or engine.last_inputs_at != now:
            return []  # the live cycle did not fetch data for this slot
        inputs = {ctx.symbol: (ctx, chain) for ctx, chain in engine.last_inputs}
        live_symbols = [s.upper() for s in self.orch.config.runtime.rules_symbols]
        extra = sorted({s for b in self.books for s in (b.symbols or ())} - set(live_symbols))
        for sym in extra:
            try:
                ctx, chain = await engine._context(sym, now)
            except Exception as exc:
                logger.warning("Shadow context for %s failed: %s", sym, exc)
                continue
            if ctx is not None and not chain.empty:
                inputs[sym] = (ctx, chain)
        notes: list[str] = []
        for book in self.books:
            symbols = book.symbols or tuple(live_symbols)
            book_inputs = [inputs[s] for s in symbols if s in inputs]
            try:
                notes.extend(self._run_book(book, now, engine, book_inputs))
            except Exception as exc:
                logger.warning("Shadow book %s cycle failed: %s", book.name, exc)
        return notes

    def _run_book(
        self, book: ShadowBook, now: datetime, engine: Any, inputs: list[tuple[Any, Any]]
    ) -> list[str]:
        book.roll_day(now)
        orch = self.orch
        notes: list[str] = []
        positions = orch._tracked_as_positions(now, book.tracker)
        state = DailyRiskState(trading_date=now.date())
        live = {
            (a.underlying, frozenset(leg["symbol"] for leg in a.legs))
            for a in orch.advisory_tracker.get_open_tracked()
        }
        for ctx, chain in inputs:
            for rp in engine.proposals_for(
                ctx, chain, now, book.params, book.memory, book.liquidity
            ):
                it = rp.intent
                product = "NRML" if it.holding == "swing" else "MIS"
                if any(
                    p.underlying == it.underlying and p.product == product and p.book == it.book
                    for p in positions
                ):
                    continue
                if rp.violations:
                    book.tracker.record_signal(now, ctx, it, "BLOCKED", "; ".join(rp.violations))
                    continue
                if rp.plan is None:
                    book.tracker.record_signal(now, ctx, it, "NO_PLAN", "no liquid legs")
                    continue
                verdict = orch.risk_gate.evaluate_entry(
                    plan=rp.plan,
                    account=orch._get_account_snapshot(now, positions),
                    state=state,
                    active_positions=positions,
                    now_ist=now,
                )
                if not verdict.approved:
                    # positional setups fire from 14:45 but only the 15:15 slot may enter:
                    # a signal outside the entry window was never a candidate trade
                    if not any("entry window" in r for r in verdict.reasons):
                        book.tracker.record_signal(now, ctx, it, "GATE", "; ".join(verdict.reasons))
                    continue
                cutoff = orch.config.runtime.positional_entry_send_cutoff_ist
                if product == "NRML" and cutoff:
                    # live suppresses positional entries a slow cycle would send too late
                    ch, cm = (int(x) for x in cutoff.split(":"))
                    if orch.wall_clock().astimezone(now.tzinfo).time() >= time(ch, cm):
                        book.tracker.record_signal(now, ctx, it, "GATE", f"past {cutoff} cutoff")
                        continue
                advisory = orch._advisory_from(rp, verdict, now)
                adv_id = book.tracker.record_advisory(advisory, entry_spot=ctx.spot)
                legs = frozenset(leg["symbol"] for leg in advisory.legs)
                book.tracker.record_signal(
                    now, ctx, it, "OPENED", it.reason, adv_id, (it.underlying, legs) in live
                )
                key = (it.underlying, it.strategy)
                book.memory.fired[key] = book.memory.fired.get(key, 0) + 1
                positions = positions + [
                    p
                    for p in orch._tracked_as_positions(now, book.tracker)
                    if p.plan_id == f"ADV-{adv_id}"
                ]
                notes.append(
                    f"shadow {book.name}: {it.underlying} {it.strategy} {advisory.direction} "
                    f"x{verdict.approved_lots}"
                )
        return notes

    async def check_exits(self, now: datetime, spot_by_sym: dict[str, float]) -> int:
        """Run the live exit rules on every book's open trades; return exits closed."""
        open_by_book = {b.name: b.tracker.get_open_tracked() for b in self.books}
        open_all = [a for items in open_by_book.values() for a in items]
        if not open_all:
            return 0
        spots = dict(spot_by_sym)
        missing = sorted({a.underlying for a in open_all} - set(spots))
        if missing:
            spots.update(await self.orch._closed_bar_spots(missing, now))
        symbols = sorted({leg["symbol"] for a in open_all for leg in a.legs})
        quotes: dict[str, Any] = {}
        get_quotes = getattr(self.orch.provider, "get_quotes", None)
        if symbols and get_quotes is not None:
            try:
                quotes = await get_quotes(symbols)
            except Exception as exc:
                logger.warning("Shadow leg quotes failed (premium exits skipped): %s", exc)
        closed = 0
        for book in self.books:
            if not open_by_book[book.name]:
                continue
            try:
                book.roll_day(now)
                book.tracker.evaluate_live_alerts(
                    spot_by_symbol=spots,
                    now_ist=now,
                    squareoff_ist=self.orch.config.risk.auto_squareoff_ist,
                    leg_quotes=quotes,
                )
                for a in book.tracker.settle_exits(now):
                    closed += 1
                    if a.exit_reason in AdvisoryTracker.STOP_REASONS and a.strategy:
                        book.memory.stopped.add((a.underlying, a.strategy, a.direction))
                    logger.info(
                        "Shadow %s: closed #%d %s %s (%s), est P&L %s",
                        book.name,
                        a.advisory_id,
                        a.underlying,
                        a.strategy,
                        a.exit_reason,
                        "n/a" if a.est_pnl_inr is None else f"{a.est_pnl_inr:+.0f}",
                    )
            except Exception as exc:
                logger.warning("Shadow book %s exit check failed: %s", book.name, exc)
        return closed


EXPIRY_STRADDLE_START = "2026-12-01"  # first recorded session


def expiry_straddle_rows(recordings_dir: str | Path, symbol: str = "NIFTY") -> list[dict]:
    """Shadow book EXPIRY_STRADDLE: the 09:20 expiry-day straddle scored on each recorded
    session (``<recordings_dir>/<date>/option_chains.parquet``). It needs per-leg stops, which
    the live tracker does not model, so it is scored from the recordings, not in the cycle."""
    from ai_automator.backtest.zero_dte_check import load_recorded_day, score_recorded_straddle

    rows = []
    for day_dir in sorted(Path(recordings_dir).glob("20*")):
        if day_dir.name < EXPIRY_STRADDLE_START:
            continue
        try:
            rec = load_recorded_day(day_dir)
            row = score_recorded_straddle(rec, symbol) if rec is not None and len(rec) else None
        except Exception as exc:
            logger.warning("Expiry straddle scoring failed for %s: %s", day_dir.name, exc)
            continue
        if row:
            rows.append(row)
    return rows


def shadow_report(shadow_dir: str | Path, recordings_dir: str | Path | None = None) -> str:
    """Per-book summary of closed shadow trades, open trades and signals. "Extra" counts only
    trades the live book did not also hold (what a sleeve or variant would have added).
    With ``recordings_dir`` (the live recordings), also the EXPIRY_STRADDLE book."""
    root = Path(shadow_dir)
    dbs = sorted(root.glob("*.db"))
    straddle = expiry_straddle_rows(recordings_dir) if recordings_dir else []
    if not dbs and not straddle:
        return f"No shadow books in {root}"
    lines = [
        f"{'Book':<16} {'Closed':>6} {'Win%':>5} {'P&L INR':>9} {'Avg/lot':>8} {'Worst':>8} "
        f"{'Open':>4} | {'Extra':>5} {'Win%':>5} {'P&L INR':>9} | Signals open/blk/gate/noplan"
    ]
    closed_sql = """SELECT COUNT(*), SUM(t.est_pnl_inr > 0), SUM(t.est_pnl_inr),
                          AVG(t.est_pnl_inr / MAX(t.approved_lots, 1)), MIN(t.est_pnl_inr)
                   FROM tracked_advisories t
                   LEFT JOIN shadow_signals s ON s.advisory_id = t.advisory_id
                   WHERE t.status = 'CLOSED' {extra}"""
    for db in dbs:
        conn = sqlite3.connect(db)
        try:
            n, wins, total, avg_lot, worst = conn.execute(closed_sql.format(extra="")).fetchone()
            xn, xwins, xtotal, _, _ = conn.execute(
                closed_sql.format(extra="AND COALESCE(s.same_as_live, 0) = 0")
            ).fetchone()
            n_open = conn.execute(
                "SELECT COUNT(*) FROM tracked_advisories WHERE status != 'CLOSED'"
            ).fetchone()[0]
            sig = dict(conn.execute("SELECT status, COUNT(*) FROM shadow_signals GROUP BY status"))
        finally:
            conn.close()

        def pct(w: int | None, k: int) -> str:
            return f"{100 * (w or 0) / k:.0f}" if k else "-"

        lines.append(
            f"{db.stem:<16} {n:>6} {pct(wins, n):>5} {total or 0:>9,.0f} {avg_lot or 0:>8,.0f} "
            f"{worst or 0:>8,.0f} {n_open:>4} | {xn:>5} {pct(xwins, xn):>5} {xtotal or 0:>9,.0f} "
            f"| {sig.get('OPENED', 0)}/{sig.get('BLOCKED', 0)}/{sig.get('GATE', 0)}/"
            f"{sig.get('NO_PLAN', 0)}"
        )
    if straddle:
        n = len(straddle)
        pnl = [r["pnl_inr"] for r in straddle]
        wins = sum(p > 0 for p in pnl)
        lines.append(
            f"{'EXPIRY_STRADDLE':<16} {n:>6} {100 * wins / n:>5.0f} {sum(pnl):>9,.0f} "
            f"{sum(pnl) / n:>8,.0f} {min(pnl):>8,.0f} {0:>4} | {n:>5} {100 * wins / n:>5.0f} "
            f"{sum(pnl):>9,.0f} | stops {sum(r['stops'] for r in straddle)}"
        )
    lines.append(
        "P&L: closed at the exit alert's bid/ask, before charges. Few trades say little; "
        "see docs/shadow-books.md."
    )
    if straddle:
        lines.append(
            "EXPIRY_STRADDLE: NIFTY expiry days from the 5-min recordings (1 lot, 09:20 entry, "
            "30% per-leg stops, out by 15:15); snapshots miss short spikes."
        )
    return "\n".join(lines)
