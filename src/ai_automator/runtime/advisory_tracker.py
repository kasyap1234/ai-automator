"""SQLite-backed tracker for Telegram strategy advisories: exit/trail alerts & EOD scorecard."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from ai_automator.interfaces.telegram import (
    StrategyAdvisory,
    entry_cash_per_unit,
    legs_quantity,
)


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
    status: str = "OPEN"  # OPEN | CLOSED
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
    shorts bought back at the ask (the backtest's ``_mark_cost_to_close``)."""
    total = 0.0
    for leg in legs:
        q = quotes.get(leg["symbol"])
        if q is None:
            return None
        bid = float(getattr(q, "bid", 0.0) or 0.0)
        ask = float(getattr(q, "ask", 0.0) or 0.0)
        ltp = float(getattr(q, "ltp", 0.0) or 0.0)
        ratio = int(leg.get("ratio", 1) or 1)
        if leg["side"] == "BUY":
            px = bid if bid > 0 else ltp
            total += px * ratio
        else:
            px = ask if ask > 0 else ltp
            total -= px * ratio
        if px <= 0:
            return None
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
            ):
                if name not in cols:
                    conn.execute(f"ALTER TABLE tracked_advisories ADD COLUMN {name} {ddl}")

    def record_advisory(
        self,
        advisory: StrategyAdvisory,
        entry_spot: float,
        auto_track: bool = True,
    ) -> int:
        """Persist a TAKE_TRADE or NO_TRADE advisory for live monitoring & EOD scoring."""
        is_open = advisory.should_trade and advisory.verdict_label == "TAKE_TRADE"
        status = "OPEN" if is_open else "CLOSED"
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
        with self._connect() as conn:
            if trading_date is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM tracked_advisories
                    WHERE status = 'OPEN' AND user_took = 1
                      AND (trading_date = ? OR product = 'NRML')
                    ORDER BY advisory_id ASC
                    """,
                    (trading_date.isoformat(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM tracked_advisories
                    WHERE status = 'OPEN' AND user_took = 1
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
            spot = spot_by_symbol.get(adv.underlying)
            if spot is None or spot <= 0:
                continue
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
                days_left = (adv.expiry - today).days if adv.expiry is not None else None
                held = int(np.busday_count(adv.trading_date, today))
                if days_left is not None and days_left <= adv.exit_days_before_expiry:
                    time_note = f"{days_left} day(s) to expiry `{adv.expiry}`"
                elif adv.max_hold_days and held >= adv.max_hold_days:
                    time_note = f"Max hold reached ({held} sessions)"
            swing_time_exit = bool(time_note)

            hit_sl = False
            hit_target = False
            hit_trail = False

            if adv.direction == "BULLISH":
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
            elif adv.direction == "BEARISH":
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
            else:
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
                    outcome = "WIN" if blended_r > 0.1 else ("LOSS" if blended_r < -0.1 else "FLAT")
                    self._close_advisory(
                        adv.advisory_id, outcome, blended_r, spot, "TRAIL_STOP_HIT", now_ist
                    )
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
                    self._close_advisory(adv.advisory_id, "LOSS", est_r, spot, "SL_HIT", now_ist)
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
                self._close_advisory(adv.advisory_id, "WIN", est_r, spot, "TARGET_HIT", now_ist)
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
                    self._close_advisory(
                        adv.advisory_id, "WIN", est_r, spot, "PREMIUM_TARGET", now_ist
                    )
                    title = f"PREMIUM TARGET: {adv.underlying} — BOOK PROFITS"
                    what = (
                        f"{adv.premium_target_pct:.0%} of the credit captured: cost to close "
                        f"`{cost:.2f}` vs credit `{credit:.2f}`/unit. Close the `{adv.action}` now."
                    )
                else:
                    self._close_advisory(
                        adv.advisory_id, "LOSS", est_r, spot, "PREMIUM_STOP", now_ist
                    )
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
                        body=f"{what} Spot `{spot:.2f}` | Premium R: `{est_r:+.2f}`.",
                        urgent=prem_hit == "STOP",
                    )
                )
            elif hit_trail:
                self._mark_trail_sent_and_breakeven(adv)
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
                est_r = self._compute_r_multiple(adv, spot)
                outcome = "WIN" if est_r > 0.1 else ("LOSS" if est_r < -0.1 else "FLAT")
                self._close_advisory(
                    adv.advisory_id, outcome, est_r, spot, "SWING_TIME_EXIT", now_ist
                )
                alerts.append(
                    AdvisoryAlert(
                        advisory_id=adv.advisory_id,
                        underlying=adv.underlying,
                        title=f"POSITIONAL TIME EXIT: {adv.underlying}",
                        body=(
                            f"{time_note}. Close the positional "
                            f"`{adv.action}` now. Spot `{spot:.2f}` | Spot R: `{est_r:+.2f}`."
                        ),
                        urgent=True,
                    )
                )
            elif is_squareoff and not positional:
                est_r = self._compute_r_multiple(adv, spot)
                outcome = "WIN" if est_r > 0.1 else ("LOSS" if est_r < -0.1 else "FLAT")
                self._close_advisory(
                    adv.advisory_id, outcome, est_r, spot, "EOD_SQUAREOFF", now_ist
                )
                alerts.append(
                    AdvisoryAlert(
                        advisory_id=adv.advisory_id,
                        underlying=adv.underlying,
                        title=f"EOD SQUAREOFF: {adv.underlying}",
                        body=(
                            f"Intraday squareoff time `{squareoff_ist} IST` reached. "
                            f"Spot `{spot:.2f}` | Spot R: `{est_r:+.2f}`."
                        ),
                        urgent=True,
                    )
                )

            if len(alerts) > n_before and not alerts[-1].title.startswith("TRAIL ALERT"):
                # spot R says how far spot moved vs the stop; the money is what was made/lost
                money = money_pnl(adv.legs, adv.approved_lots, leg_quotes)
                if money is not None:
                    alerts[-1].body += _money_text(money, adv.approved_lots)
                    self._set_est_pnl(adv.advisory_id, money[0])

        return alerts

    def _set_est_pnl(self, advisory_id: int, pnl_inr: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE tracked_advisories SET est_pnl_inr = ? WHERE advisory_id = ?",
                (pnl_inr, advisory_id),
            )

    def _mark_trail_sent_and_breakeven(self, adv: TrackedAdvisory) -> None:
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

    def _close_advisory(
        self,
        advisory_id: int,
        outcome: str,
        estimated_r: float,
        exit_spot: float,
        exit_reason: str,
        closed_at: datetime | None = None,
        est_pnl_inr: float | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tracked_advisories
                SET status = 'CLOSED', outcome = ?, estimated_r = ?,
                    exit_spot = ?, exit_reason = ?, closed_at = ?, est_pnl_inr = ?
                WHERE advisory_id = ?
                """,
                (
                    outcome,
                    estimated_r,
                    exit_spot,
                    exit_reason,
                    (closed_at or datetime.now()).isoformat(),
                    est_pnl_inr,
                    advisory_id,
                ),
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
                WHERE status = 'CLOSED' AND substr(closed_at, 1, 10) = ?
                  AND exit_reason IN ({",".join("?" * len(self.STOP_REASONS))})
                """,
                (day.isoformat(), *self.STOP_REASONS),
            ).fetchall()
        return [self._row_to_model(r) for r in rows]

    def close_stale_intraday(self, today: date) -> int:
        """MIS advisories from earlier days left OPEN (daemon down at squareoff)."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE tracked_advisories
                SET status = 'CLOSED', outcome = 'FLAT', exit_reason = 'EOD_UNTRACKED'
                WHERE status = 'OPEN' AND product != 'NRML' AND trading_date < ?
                """,
                (today.isoformat(),),
            )
            return int(cur.rowcount or 0)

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
