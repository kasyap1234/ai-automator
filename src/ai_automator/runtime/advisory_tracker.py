"""SQLite-backed tracker for Telegram strategy advisories: exit/trail alerts & EOD scorecard."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Callable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ai_automator.execution_models import DailyRiskState
from ai_automator.interfaces.telegram import (
    StrategyAdvisory,
    entry_cash_per_unit,
    legs_quantity,
)
from ai_automator.market_calendar import nse_calendar


class TrackedAdvisory(BaseModel):
    advisory_id: int
    trading_date: date
    created_at: datetime
    underlying: str
    regime: str
    action: str
    direction: str
    verdict_label: str
    entry_spot: float
    invalidation_low: float | None = None
    invalidation_high: float | None = None
    target_price: float | None = None
    approved_lots: int = 0
    position_size_scale: float = 1.0
    user_took: bool = False
    trail_alert_sent: bool = False
    status: str = "OPEN"  # ENTRY_UNCONFIRMED | OPEN | EXIT_REQUESTED | CLOSED
    outcome: str = ""  # WIN | LOSS | FLAT | EOD_CLOSED
    estimated_r: float = 0.0
    exit_spot: float | None = None
    exit_reason: str = ""
    product: str = "MIS"
    strategy: str = ""
    expiry: date | None = None
    max_hold_days: int | None = None
    exit_days_before_expiry: int = 0
    legs: list[dict[str, Any]] = []
    entry_credit: float | None = None
    premium_target_pct: float | None = None
    premium_stop_mult: float | None = None
    estimated_margin_inr: float = 0.0
    max_loss_cap_inr: float = 0.0
    est_pnl_inr: float | None = None
    confirmed_pnl_inr: float | None = None

    @property
    def tracks_premium(self) -> bool:
        return bool(
            self.legs
            and self.entry_credit is not None
            and self.entry_credit > 0
            and (self.premium_target_pct is not None or self.premium_stop_mult is not None)
        )


def _leg_close_value(legs: list[dict[str, Any]], quotes: dict[str, Any]) -> float | None:
    """Per-unit value received (+) / paid (-) to close every leg now: longs sold at the bid,
    shorts bought back at the ask (the backtest's ``_mark_cost_to_close``).

    A long wing with no bid is worth 0 to close (nobody will buy it): that is conservative
    for the take-profit and the loss guard, and keeps a far wing that nobody quotes from
    switching premium exits off. A short leg still needs a real ask."""
    total = 0.0
    for leg in legs:
        q = quotes.get(leg["symbol"])
        if q is None:
            return None
        bid = float(getattr(q, "bid", 0.0) or 0.0)
        ask = float(getattr(q, "ask", 0.0) or 0.0)
        if not (math.isfinite(bid) and math.isfinite(ask)):
            return None
        ratio = int(leg.get("ratio", 1) or 1)
        if leg["side"] == "BUY":
            if bid < 0 or (bid > 0 and ask > 0 and bid > ask):
                return None
            total += max(0.0, bid) * ratio
        else:
            if ask <= 0 or (bid > 0 and bid > ask):
                return None
            total -= ask * ratio
    return total


def money_pnl(
    legs: list[dict[str, Any]], lots: int, quotes: dict[str, Any] | None
) -> tuple[float, float, float] | None:
    """(P&L INR, entry cash/unit, close value/unit) of closing the structure now at the
    bid/ask, against a market entry at the alert's quotes. None without quotes."""
    if not legs or not quotes or lots <= 0:
        return None
    entry = entry_cash_per_unit(legs)
    val = _leg_close_value(legs, quotes)
    qty = legs_quantity(legs, lots)
    if entry is None or val is None or qty <= 0:
        return None
    return round((val + entry) * qty, 0), entry, val


def _money_text(money: tuple[float, float, float] | None, lots: int) -> str:
    if money is None:
        return ""
    pnl, entry, val = money
    if entry < 0:
        detail = f"debit {-entry:.2f} -> worth {val:.2f}/unit"
    else:
        detail = f"credit {entry:.2f} -> cost to close {-val:.2f}/unit"
    return f" Est. P&L `INR {pnl:+,.0f}` for {lots} lot(s) ({detail}, before charges)."


class AdvisoryAlert(BaseModel):
    alert_id: int = 0
    advisory_id: int
    underlying: str
    title: str
    body: str
    urgent: bool = False


class AdvisoryTracker:
    """Tracks emitted advisories, sends live SL/Trail/Target alerts, and builds AI scorecards."""

    def __init__(self, sqlite_path: str | Path) -> None:
        self.db_path = Path(sqlite_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tracked_advisories (
                    advisory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trading_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    underlying TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    action TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    verdict_label TEXT NOT NULL,
                    entry_spot REAL NOT NULL,
                    invalidation_low REAL,
                    invalidation_high REAL,
                    target_price REAL,
                    approved_lots INTEGER NOT NULL DEFAULT 0,
                    position_size_scale REAL NOT NULL DEFAULT 1.0,
                    user_took INTEGER NOT NULL DEFAULT 0,
                    trail_alert_sent INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    outcome TEXT NOT NULL DEFAULT '',
                    estimated_r REAL NOT NULL DEFAULT 0.0,
                    exit_spot REAL,
                    exit_reason TEXT NOT NULL DEFAULT ''
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(tracked_advisories)")}
            for name, ddl in (
                ("product", "TEXT NOT NULL DEFAULT 'MIS'"),
                ("strategy", "TEXT NOT NULL DEFAULT ''"),
                ("expiry", "TEXT"),
                ("max_hold_days", "INTEGER"),
                ("exit_days_before_expiry", "INTEGER NOT NULL DEFAULT 0"),
                ("legs_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("entry_credit", "REAL"),
                ("premium_target_pct", "REAL"),
                ("premium_stop_mult", "REAL"),
                ("estimated_margin_inr", "REAL NOT NULL DEFAULT 0.0"),
                ("max_loss_cap_inr", "REAL NOT NULL DEFAULT 0.0"),
                ("closed_at", "TEXT"),
                ("est_pnl_inr", "REAL"),  # money P&L from leg quotes at the exit alert
                ("confirmed_pnl_inr", "REAL"),
                ("exit_requested_at", "TEXT"),
            ):
                if name not in cols:
                    conn.execute(f"ALTER TABLE tracked_advisories ADD COLUMN {name} {ddl}")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS advisory_alert_outbox (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    advisory_id INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    delivered INTEGER NOT NULL DEFAULT 0
                )"""
            )

    def record_advisory(
        self,
        advisory: StrategyAdvisory,
        entry_spot: float,
        auto_track: bool = True,
        pending_delivery: bool = False,
    ) -> int:
        """Persist a TAKE_TRADE or NO_TRADE advisory for live monitoring & EOD scoring."""
        is_open = advisory.should_trade and advisory.verdict_label == "TAKE_TRADE"
        status = "OPEN" if is_open else "CLOSED"
        if is_open and pending_delivery:
            status = "ENTRY_UNCONFIRMED"
        user_took = 1 if (is_open and auto_track) else 0
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tracked_advisories (
                    trading_date, created_at, underlying, regime, action, direction,
                    verdict_label, entry_spot, invalidation_low, invalidation_high,
                    target_price, approved_lots, position_size_scale, user_took, status,
                    product, strategy, expiry, max_hold_days, exit_days_before_expiry,
                    legs_json, entry_credit, premium_target_pct, premium_stop_mult,
                    estimated_margin_inr, max_loss_cap_inr
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?)
                """,
                (
                    advisory.timestamp.date().isoformat(),
                    advisory.timestamp.isoformat(),
                    advisory.underlying,
                    advisory.regime,
                    advisory.action,
                    advisory.direction,
                    advisory.verdict_label,
                    entry_spot,
                    advisory.invalidation_low,
                    advisory.invalidation_high,
                    advisory.target_price,
                    advisory.approved_lots,
                    advisory.position_size_scale,
                    user_took,
                    status,
                    advisory.product,
                    advisory.strategy,
                    advisory.expiry,
                    advisory.max_hold_days,
                    advisory.exit_days_before_expiry,
                    json.dumps(advisory.legs),
                    advisory.entry_credit,
                    advisory.premium_target_pct,
                    advisory.premium_stop_mult,
                    advisory.estimated_margin_inr,
                    advisory.max_loss_cap_inr,
                ),
            )
            return int(cur.lastrowid or 0)

    def mark_entry_delivered(self, advisory_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE tracked_advisories SET status = 'OPEN' "
                "WHERE advisory_id = ? AND status = 'ENTRY_UNCONFIRMED'",
                (advisory_id,),
            )

    def resolve_unconfirmed_entries(
        self, now: datetime, min_age_seconds: float = 60.0
    ) -> list[AdvisoryAlert]:
        """Entries whose Telegram send failed or was interrupted may still have reached the
        trader (a timeout can hide a delivered message). Track them as OPEN so their exits
        are monitored, and queue a durable notice listing the legs; the trader confirms
        ``/closed ID 0`` if they never placed it. Risk stays reserved either way."""
        out: list[AdvisoryAlert] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT * FROM tracked_advisories WHERE status = 'ENTRY_UNCONFIRMED' "
                "ORDER BY advisory_id"
            ).fetchall()
            for r in rows:
                adv = self._row_to_model(r)
                created = adv.created_at
                if created.tzinfo is None and now.tzinfo is not None:
                    created = created.replace(tzinfo=now.tzinfo)
                if (now - created).total_seconds() < min_age_seconds:
                    continue
                legs = "; ".join(
                    f"{leg.get('side', '')} {leg.get('symbol', '')}" for leg in adv.legs
                )
                alert = AdvisoryAlert(
                    advisory_id=adv.advisory_id,
                    underlying=adv.underlying,
                    title=f"ENTRY DELIVERY UNCERTAIN: {adv.underlying} #{adv.advisory_id}",
                    body=(
                        f"The {adv.strategy or adv.action} entry alert for {adv.underlying} "
                        f"({adv.approved_lots} lot(s): {legs or adv.action}) may not have "
                        f"reached you. Exits for it are now tracked. If you did NOT place "
                        f"it, send `/closed {adv.advisory_id} 0` to release its risk."
                    ),
                    urgent=True,
                )
                conn.execute(
                    "UPDATE tracked_advisories SET status = 'OPEN', user_took = 1 "
                    "WHERE advisory_id = ? AND status = 'ENTRY_UNCONFIRMED'",
                    (adv.advisory_id,),
                )
                self._queue_alert(conn, alert)
                out.append(alert)
        return out

    def mark_user_took(self, symbol: str | None = None) -> str:
        """Handle Telegram /took [SYMBOL] command to confirm active alert tracking."""
        with self._connect() as conn:
            if symbol:
                row = conn.execute(
                    """
                    SELECT advisory_id, underlying, action FROM tracked_advisories
                    WHERE status = 'OPEN' AND UPPER(underlying) = UPPER(?)
                    ORDER BY advisory_id DESC LIMIT 1
                    """,
                    (symbol.strip(),),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT advisory_id, underlying, action FROM tracked_advisories
                    WHERE status = 'OPEN'
                    ORDER BY advisory_id DESC LIMIT 1
                    """
                ).fetchone()
            if row is None:
                return "No open advisory found to track."
            conn.execute(
                "UPDATE tracked_advisories SET user_took = 1 WHERE advisory_id = ?",
                (row["advisory_id"],),
            )
            return (
                f"Tracking live SL/Trail/Target alerts for {row['underlying']} "
                f"({row['action']}) [#{row['advisory_id']}]"
            )

    def get_open_tracked(self, trading_date: date | None = None) -> list[TrackedAdvisory]:
        # Keep overdue MIS exposure too: a calendar roll does not confirm a broker exit.
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tracked_advisories
                WHERE (status IN ('OPEN', 'EXIT_REQUESTED') AND user_took = 1)
                   OR status = 'ENTRY_UNCONFIRMED'
                ORDER BY advisory_id ASC
                """
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    @staticmethod
    def _row_to_model(r: sqlite3.Row) -> TrackedAdvisory:
        return TrackedAdvisory(
            advisory_id=int(r["advisory_id"]),
            trading_date=date.fromisoformat(r["trading_date"]),
            created_at=datetime.fromisoformat(r["created_at"]),
            underlying=str(r["underlying"]),
            regime=str(r["regime"]),
            action=str(r["action"]),
            direction=str(r["direction"]),
            verdict_label=str(r["verdict_label"]),
            entry_spot=float(r["entry_spot"]),
            invalidation_low=r["invalidation_low"],
            invalidation_high=r["invalidation_high"],
            target_price=r["target_price"],
            approved_lots=int(r["approved_lots"]),
            position_size_scale=float(r["position_size_scale"]),
            user_took=bool(r["user_took"]),
            trail_alert_sent=bool(r["trail_alert_sent"]),
            status=str(r["status"]),
            outcome=str(r["outcome"]),
            estimated_r=float(r["estimated_r"]),
            exit_spot=r["exit_spot"],
            exit_reason=str(r["exit_reason"]),
            product=str(r["product"] or "MIS"),
            strategy=str(r["strategy"] or ""),
            expiry=date.fromisoformat(r["expiry"]) if r["expiry"] else None,
            max_hold_days=r["max_hold_days"],
            exit_days_before_expiry=int(r["exit_days_before_expiry"] or 0),
            legs=json.loads(r["legs_json"] or "[]"),
            entry_credit=r["entry_credit"],
            premium_target_pct=r["premium_target_pct"],
            premium_stop_mult=r["premium_stop_mult"],
            estimated_margin_inr=float(r["estimated_margin_inr"] or 0.0),
            max_loss_cap_inr=float(r["max_loss_cap_inr"] or 0.0),
            est_pnl_inr=r["est_pnl_inr"],
            confirmed_pnl_inr=r["confirmed_pnl_inr"],
        )

    @staticmethod
    def _compute_r_multiple(adv: TrackedAdvisory, exit_spot: float) -> float:
        entry = adv.entry_spot
        if entry <= 0:
            return 0.0
        if adv.direction == "BULLISH":
            risk = (entry - adv.invalidation_low) if adv.invalidation_low else entry * 0.005
            if risk <= 0:
                risk = entry * 0.005
            return round((exit_spot - entry) / risk, 2)
        if adv.direction == "BEARISH":
            risk = (adv.invalidation_high - entry) if adv.invalidation_high else entry * 0.005
            if risk <= 0:
                risk = entry * 0.005
            return round((entry - exit_spot) / risk, 2)
        # NEUTRAL (e.g., iron fly / strangle): positive if inside invalidation bounds
        low = adv.invalidation_low or (entry * 0.99)
        high = adv.invalidation_high or (entry * 1.01)
        if low <= exit_spot <= high:
            return 1.0
        return -1.0

    @staticmethod
    def _premium_max_loss_unit(adv: TrackedAdvisory) -> float:
        """Widest wing minus credit (per unit) for a credit spread / condor."""
        widths = []
        for ot in ("CE", "PE"):
            ks = [float(leg["strike"]) for leg in adv.legs if leg.get("option_type") == ot]
            if len(ks) >= 2:
                widths.append(max(ks) - min(ks))
        credit = adv.entry_credit or 0.0
        return max(0.0, (max(widths) if widths else 0.0) - credit)

    def evaluate_live_alerts(
        self,
        spot_by_symbol: dict[str, float],
        now_ist: datetime,
        squareoff_ist: str = "15:10",
        leg_quotes: dict[str, Any] | None = None,
    ) -> list[AdvisoryAlert]:
        """Check all open tracked advisories for SL, 60% Trail, Target, premium take/stop,
        positional time exits, or EOD squareoff.

        ``leg_quotes`` maps option symbol -> quote (``bid``/``ask``/``ltp``); when given, credit
        structures are also closed on premium (50% of credit captured / loss >= N x credit),
        the same premium exits the backtest uses."""
        sq_h, sq_m = (int(x) for x in squareoff_ist.split(":"))
        now_t = now_ist.timetz().replace(tzinfo=None)
        is_squareoff = now_t >= time(sq_h, sq_m)

        alerts: list[AdvisoryAlert] = []
        open_items = self.get_open_tracked(trading_date=now_ist.date())
        for adv in open_items:
            if adv.status != "OPEN":
                continue
            spot = spot_by_symbol.get(adv.underlying)
            has_spot = spot is not None and math.isfinite(spot) and spot > 0
            # A missing spot disables spot triggers, not clock or option-premium exits.
            # The entry spot is used only for formatting; it is never saved as an exit mark.
            if not has_spot:
                spot = adv.entry_spot
            spot_text = f"`{spot:.2f}`" if has_spot else "unavailable"
            n_before = len(alerts)
            positional = adv.product == "NRML"
            # positional book: flatten at the open on expiry day (backtest: keeping the last
            # overnight's theta beat exiting the session before; avoids expiry-day gamma)
            # same time exits as the backtest: expiry-day open (backstop), N days before expiry
            # at 15:00, or max-hold sessions reached at 15:00
            today = now_ist.date()
            time_note = ""
            if positional and adv.expiry is not None and today >= adv.expiry:
                time_note = f"Expiry day `{adv.expiry}`"
            elif positional and now_t >= time(15, 0):
                # NSE sessions: a weekend/holiday threshold day moves the expiry exit to the
                # session before it, and holidays do not count towards the holding period
                cal = nse_calendar()
                held = cal.sessions_in(adv.trading_date, today)
                if adv.expiry is not None and cal.expiry_exit_due(
                    today, adv.expiry, adv.exit_days_before_expiry
                ):
                    days_left = (adv.expiry - today).days
                    time_note = f"{days_left} day(s) to expiry `{adv.expiry}`"
                elif adv.max_hold_days and held >= adv.max_hold_days:
                    time_note = f"Max hold reached ({held} sessions)"
            swing_time_exit = bool(time_note)

            hit_sl = False
            hit_target = False
            hit_trail = False

            if has_spot and adv.direction == "BULLISH":
                if adv.invalidation_low is not None and spot <= adv.invalidation_low:
                    hit_sl = True
                elif adv.target_price is not None and spot >= adv.target_price:
                    hit_target = True
                elif (
                    not adv.trail_alert_sent
                    and adv.target_price is not None
                    and adv.target_price > adv.entry_spot
                    and (spot - adv.entry_spot) / (adv.target_price - adv.entry_spot) >= 0.60
                ):
                    hit_trail = True
            elif has_spot and adv.direction == "BEARISH":
                if adv.invalidation_high is not None and spot >= adv.invalidation_high:
                    hit_sl = True
                elif adv.target_price is not None and spot <= adv.target_price:
                    hit_target = True
                elif (
                    not adv.trail_alert_sent
                    and adv.target_price is not None
                    and adv.entry_spot > adv.target_price
                    and (adv.entry_spot - spot) / (adv.entry_spot - adv.target_price) >= 0.60
                ):
                    hit_trail = True
            elif has_spot:
                if (adv.invalidation_low is not None and spot <= adv.invalidation_low) or (
                    adv.invalidation_high is not None and spot >= adv.invalidation_high
                ):
                    hit_sl = True

            if adv.strategy:
                # rules playbook: the backtest holds to the original stop/target (partial_at_r
                # None), so no 60% book-half / breakeven trail alert
                hit_trail = False
            if positional:
                # match the backtest: no partial/breakeven trail on positional trades, and
                # SWING_TREND* stop AND target are judged only on the 15:15 close
                hit_trail = False
                if adv.strategy.startswith("SWING_TREND") and now_t < time(15, 15):
                    hit_sl = False
                    hit_target = False

            prem_hit = ""
            prem_pnl_unit = 0.0
            if not hit_sl and not hit_target and adv.tracks_premium and leg_quotes:
                val = _leg_close_value(adv.legs, leg_quotes)
                if val is not None:
                    credit = float(adv.entry_credit or 0.0)
                    prem_pnl_unit = val + credit
                    if (
                        adv.premium_target_pct is not None
                        and prem_pnl_unit >= adv.premium_target_pct * credit
                    ):
                        prem_hit = "TARGET"
                    elif (
                        adv.premium_stop_mult is not None
                        and -prem_pnl_unit >= adv.premium_stop_mult * credit
                    ):
                        prem_hit = "STOP"

            if hit_sl:
                est_r = self._compute_r_multiple(adv, spot)
                if adv.trail_alert_sent:
                    # 50% booked around +0.6R on trail alert, remainder exited at trailed stop
                    blended_r = round(0.5 * max(0.5, abs(est_r)) + 0.5 * est_r, 2)
                    if est_r >= -0.15:
                        blended_r = round(max(0.25, 0.5 * 0.6 + 0.5 * est_r), 2)
                    est_r, exit_reason = blended_r, "TRAIL_STOP_HIT"
                    alerts.append(
                        AdvisoryAlert(
                            advisory_id=adv.advisory_id,
                            underlying=adv.underlying,
                            title=f"TRAIL STOP HIT (BREAKEVEN): {adv.underlying}",
                            body=(
                                f"Spot `{spot:.2f}` hit trailed breakeven stop on `{adv.action}` "
                                f"({adv.direction}). Close remaining 50%. "
                                f"Est blended: `{blended_r:+.2f}R`."
                            ),
                            urgent=True,
                        )
                    )
                else:
                    exit_reason = "SL_HIT"
                    alerts.append(
                        AdvisoryAlert(
                            advisory_id=adv.advisory_id,
                            underlying=adv.underlying,
                            title=f"EXIT ALERT: {adv.underlying} SL HIT",
                            body=(
                                f"Spot `{spot:.2f}` breached invalidation on `{adv.action}` "
                                f"({adv.direction}). Close position now. Spot R: `{est_r:+.2f}`."
                            ),
                            urgent=True,
                        )
                    )
            elif hit_target:
                est_r = self._compute_r_multiple(adv, spot)
                exit_reason = "TARGET_HIT"
                alerts.append(
                    AdvisoryAlert(
                        advisory_id=adv.advisory_id,
                        underlying=adv.underlying,
                        title=f"TARGET HIT: {adv.underlying} — BOOK PROFITS",
                        body=(
                            f"Spot `{spot:.2f}` reached target `{adv.target_price:.2f}` on "
                            f"`{adv.action}`. Book profits now. Spot R: `{est_r:+.2f}`."
                        ),
                        urgent=False,
                    )
                )
            elif prem_hit:
                risk_unit = self._premium_max_loss_unit(adv)
                est_r = round(prem_pnl_unit / risk_unit, 2) if risk_unit > 0 else 0.0
                credit = float(adv.entry_credit or 0.0)
                cost = credit - prem_pnl_unit
                if prem_hit == "TARGET":
                    exit_reason = "PREMIUM_TARGET"
                    title = f"PREMIUM TARGET: {adv.underlying} — BOOK PROFITS"
                    what = (
                        f"{adv.premium_target_pct:.0%} of the credit captured: cost to close "
                        f"`{cost:.2f}` vs credit `{credit:.2f}`/unit. Close the `{adv.action}` now."
                    )
                else:
                    exit_reason = "PREMIUM_STOP"
                    title = f"EXIT ALERT: {adv.underlying} PREMIUM STOP"
                    what = (
                        f"Loss reached {adv.premium_stop_mult:g}x credit: cost to close "
                        f"`{cost:.2f}` vs credit `{credit:.2f}`/unit. Close the `{adv.action}` now."
                    )
                alerts.append(
                    AdvisoryAlert(
                        advisory_id=adv.advisory_id,
                        underlying=adv.underlying,
                        title=title,
                        body=f"{what} Spot {spot_text} | Premium R: `{est_r:+.2f}`.",
                        urgent=prem_hit == "STOP",
                    )
                )
            elif hit_trail:
                alerts.append(
                    AdvisoryAlert(
                        advisory_id=adv.advisory_id,
                        underlying=adv.underlying,
                        title=f"TRAIL ALERT: {adv.underlying} 60% TO TARGET",
                        body=(
                            f"Spot `{spot:.2f}` is 60%+ toward target `{adv.target_price:.2f}`. "
                            f"Book 50% now — tracked SL moved to breakeven `{adv.entry_spot:.2f}`."
                        ),
                        urgent=False,
                    )
                )
            elif swing_time_exit:
                est_r = self._compute_r_multiple(adv, spot) if has_spot else 0.0
                exit_reason = "SWING_TIME_EXIT"
                alerts.append(
                    AdvisoryAlert(
                        advisory_id=adv.advisory_id,
                        underlying=adv.underlying,
                        title=f"POSITIONAL TIME EXIT: {adv.underlying}",
                        body=(
                            f"{time_note}. Close the positional "
                            f"`{adv.action}` now. Spot {spot_text}."
                        ),
                        urgent=True,
                    )
                )
            elif not positional and (is_squareoff or adv.trading_date < today):
                est_r = self._compute_r_multiple(adv, spot) if has_spot else 0.0
                exit_reason = "EOD_SQUAREOFF"
                alerts.append(
                    AdvisoryAlert(
                        advisory_id=adv.advisory_id,
                        underlying=adv.underlying,
                        title=f"EOD SQUAREOFF: {adv.underlying}",
                        body=(
                            f"Intraday squareoff time `{squareoff_ist} IST` reached. "
                            f"Spot {spot_text}."
                        ),
                        urgent=True,
                    )
                )

            if len(alerts) > n_before and not alerts[-1].title.startswith("TRAIL ALERT"):
                # spot R says how far spot moved vs the stop; the money is what was made/lost
                money = money_pnl(adv.legs, adv.approved_lots, leg_quotes)
                if money is not None:
                    alerts[-1].body += _money_text(money, adv.approved_lots)
                if not has_spot:
                    alerts[-1].body += " Spot unavailable; no spot-based result inferred."
                alerts[-1].body += (
                    f" Exposure remains reserved. After closing ALL legs in your broker, "
                    f"confirm `/closed {adv.advisory_id} NET_PNL_INR` (after charges)."
                )
                self._request_exit(
                    adv.advisory_id,
                    alerts[-1],
                    est_r,
                    spot if has_spot else None,
                    exit_reason,
                    now_ist,
                    money[0] if money is not None else None,
                )
            elif len(alerts) > n_before:
                self._mark_trail_sent_and_breakeven(adv, alerts[-1])

        return alerts

    def _mark_trail_sent_and_breakeven(self, adv: TrackedAdvisory, alert: AdvisoryAlert) -> None:
        new_low = adv.invalidation_low
        new_high = adv.invalidation_high
        if adv.direction == "BULLISH" and adv.entry_spot > 0:
            new_low = max(new_low or adv.entry_spot, adv.entry_spot)
        elif adv.direction == "BEARISH" and adv.entry_spot > 0:
            new_high = min(new_high or adv.entry_spot, adv.entry_spot)
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tracked_advisories
                SET trail_alert_sent = 1, invalidation_low = ?, invalidation_high = ?
                WHERE advisory_id = ?
                """,
                (new_low, new_high, adv.advisory_id),
            )
            self._queue_alert(conn, alert)

    def get_day_history(self, trading_date: date) -> list[TrackedAdvisory]:
        """All TAKE_TRADE advisories emitted on ``trading_date`` (open or closed)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tracked_advisories
                WHERE trading_date = ? AND verdict_label = 'TAKE_TRADE'
                ORDER BY advisory_id ASC
                """,
                (trading_date.isoformat(),),
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def _request_exit(
        self,
        advisory_id: int,
        alert: AdvisoryAlert,
        estimated_r: float,
        exit_spot: float | None,
        exit_reason: str,
        requested_at: datetime,
        est_pnl_inr: float | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tracked_advisories
                SET status = 'EXIT_REQUESTED', outcome = '', estimated_r = ?,
                    exit_spot = ?, exit_reason = ?, exit_requested_at = ?, est_pnl_inr = ?
                WHERE advisory_id = ?
                """,
                (
                    estimated_r,
                    exit_spot,
                    exit_reason,
                    requested_at.isoformat(),
                    est_pnl_inr,
                    advisory_id,
                ),
            )
            self._queue_alert(conn, alert)

    @staticmethod
    def _queue_alert(conn: sqlite3.Connection, alert: AdvisoryAlert) -> None:
        cur = conn.execute(
            "INSERT INTO advisory_alert_outbox (advisory_id, payload_json) VALUES (?, ?)",
            (alert.advisory_id, alert.model_dump_json()),
        )
        alert.alert_id = int(cur.lastrowid)

    def pending_alerts(self) -> list[AdvisoryAlert]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM advisory_alert_outbox WHERE delivered = 0 ORDER BY alert_id"
            ).fetchall()
        return [
            AdvisoryAlert.model_validate_json(r["payload_json"]).model_copy(
                update={"alert_id": r["alert_id"]}
            )
            for r in rows
        ]

    def mark_alert_delivered(self, alert_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE advisory_alert_outbox SET delivered = 1 WHERE alert_id = ?", (alert_id,)
            )

    def confirm_closed(
        self,
        advisory_id: int,
        pnl_inr: float,
        now: datetime,
        update_risk: Callable[[DailyRiskState], DailyRiskState],
    ) -> bool:
        """Only called after the operator confirms all legs closed and NET rupee P&L."""
        if not math.isfinite(pnl_inr):
            raise ValueError("P&L must be finite")
        outcome = "WIN" if pnl_inr > 0 else ("LOSS" if pnl_inr < 0 else "FLAT")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, verdict_label FROM tracked_advisories WHERE advisory_id = ?",
                (advisory_id,),
            ).fetchone()
            if row is None or row["status"] == "CLOSED" or row["verdict_label"] != "TAKE_TRADE":
                return False
            key = now.date().isoformat()
            saved = conn.execute(
                "SELECT payload_json FROM daily_risk_state WHERE trading_date = ?", (key,)
            ).fetchone()
            state = (
                DailyRiskState.model_validate_json(saved[0])
                if saved
                else DailyRiskState(trading_date=now.date())
            )
            state = update_risk(state)
            conn.execute(
                """INSERT INTO daily_risk_state (trading_date, payload_json) VALUES (?, ?)
                   ON CONFLICT(trading_date) DO UPDATE SET payload_json = excluded.payload_json,
                   updated_at = CURRENT_TIMESTAMP""",
                (key, state.model_dump_json()),
            )
            conn.execute(
                """UPDATE tracked_advisories SET status = 'CLOSED', outcome = ?,
                   confirmed_pnl_inr = ?, closed_at = ?, estimated_r =
                   CASE WHEN max_loss_cap_inr > 0 THEN ? / max_loss_cap_inr ELSE 0 END
                   WHERE advisory_id = ? AND status != 'CLOSED'""",
                (outcome, pnl_inr, now.isoformat(), pnl_inr, advisory_id),
            )
            conn.execute(
                "UPDATE advisory_alert_outbox SET delivered = 1 WHERE advisory_id = ?",
                (advisory_id,),
            )
            return True

    def confirmed_pnl_total(self) -> float:
        with self._connect() as conn:
            return float(
                conn.execute(
                    "SELECT COALESCE(SUM(confirmed_pnl_inr), 0) FROM tracked_advisories"
                ).fetchone()[0]
            )

    def get_advisory(self, advisory_id: int) -> TrackedAdvisory | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tracked_advisories WHERE advisory_id = ?", (advisory_id,)
            ).fetchone()
        return self._row_to_model(row) if row is not None else None

    STOP_REASONS = ("SL_HIT", "TRAIL_STOP_HIT", "PREMIUM_STOP")

    def get_stops_on(self, day: date) -> list[TrackedAdvisory]:
        """Advisories stopped out on ``day`` (whenever they were opened) for checklist C4."""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM tracked_advisories
                WHERE substr(COALESCE(exit_requested_at, closed_at), 1, 10) = ?
                  AND exit_reason IN ({",".join("?" * len(self.STOP_REASONS))})
                """,
                (day.isoformat(), *self.STOP_REASONS),
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def close_stale_intraday(self, today: date) -> int:
        """Count overdue MIS advisories; never assume a broker position was closed."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM tracked_advisories
                WHERE status IN ('OPEN', 'EXIT_REQUESTED')
                  AND product != 'NRML' AND trading_date < ?
                """,
                (today.isoformat(),),
            ).fetchone()
            return int(row[0])

    def get_recent_scorecard(
        self,
        as_of_date: date,
        lookback_days: int = 10,
    ) -> dict[str, Any]:
        """Build a compact rolling performance scorecard to calibrate AI #1 and AI #2."""
        since = (as_of_date - timedelta(days=lookback_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM tracked_advisories
                WHERE status = 'CLOSED'
                  AND verdict_label = 'TAKE_TRADE'
                  AND outcome != ''
                  AND confirmed_pnl_inr IS NOT NULL
                  AND trading_date >= ?
                ORDER BY advisory_id DESC
                LIMIT 50
                """,
                (since,),
            ).fetchall()

        if not rows:
            return {}

        wins = sum(1 for r in rows if r["outcome"] == "WIN")
        losses = sum(1 for r in rows if r["outcome"] == "LOSS")
        total = len(rows)
        avg_r = round(sum(float(r["estimated_r"]) for r in rows) / total, 2)

        by_action: dict[str, dict[str, Any]] = {}
        by_regime: dict[str, dict[str, Any]] = {}
        for r in rows:
            act = str(r["action"])
            reg = str(r["regime"])
            for bucket, key in ((by_action, act), (by_regime, reg)):
                stat = bucket.setdefault(key, {"trades": 0, "wins": 0, "sum_r": 0.0})
                stat["trades"] += 1
                if r["outcome"] == "WIN":
                    stat["wins"] += 1
                stat["sum_r"] += float(r["estimated_r"])

        def _summarize(bucket: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
            return {
                k: {
                    "trades": v["trades"],
                    "win_rate_pct": round((v["wins"] / v["trades"]) * 100.0, 1),
                    "avg_r": round(v["sum_r"] / v["trades"], 2),
                }
                for k, v in bucket.items()
            }

        return {
            "lookback_days": lookback_days,
            "total_scored_trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round((wins / total) * 100.0, 1),
            "avg_r": avg_r,
            "by_action": _summarize(by_action),
            "by_regime": _summarize(by_regime),
            "recent_5": [
                {
                    "date": r["trading_date"],
                    "symbol": r["underlying"],
                    "action": r["action"],
                    "outcome": r["outcome"],
                    "est_r": r["estimated_r"],
                }
                for r in rows[:5]
            ],
        }
