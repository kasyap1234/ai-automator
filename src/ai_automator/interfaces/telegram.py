"""Telegram Bot API alerts, chart approvals, and authorized command dispatch."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from ai_automator.config import TelegramConfig

logger = logging.getLogger(__name__)

# transport errors raised before the request reached Telegram: safe to retry
_NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

_MD_SPECIAL = ("_", "*", "`", "[")


def md_escape(text: str) -> str:
    """Escape free text for Telegram legacy Markdown (outside entities).

    Strategy reasons and names contain underscores (``HIGH_VOL``, ``credit_spread``); an
    unbalanced ``_`` makes Telegram reject the whole message with HTTP 400.
    """
    out = str(text)
    for ch in _MD_SPECIAL:
        out = out.replace(ch, "\\" + ch)
    return out


def _code(text: object) -> str:
    """Inline code span (no escaping needed inside, but a backtick would end it)."""
    return "`" + str(text).replace("`", "'") + "`"


class StrategyAdvisory(BaseModel):
    """Structured final strategy broadcast sent via Telegram in advisory mode."""

    timestamp: datetime
    advisory_id: int | None = None
    regime: str
    underlying: str
    should_trade: bool
    verdict_label: str  # TAKE_TRADE | NO_TRADE_AFTER_DEBATE | NO_TRADE_RISK_GATE
    action: str
    direction: str
    legs_summary: list[str] = Field(default_factory=list)
    approved_lots: int = 0
    total_quantity: int = 0
    position_size_scale: float = 1.0
    max_loss_cap_inr: float = 0.0
    estimated_margin_inr: float = 0.0
    computed_rr: float | None = None
    invalidation_low: float | None = None
    invalidation_high: float | None = None
    target_price: float | None = None
    initial_thesis: str = ""
    counter_argument: str = ""
    risk_flags: list[str] = Field(default_factory=list)
    final_decision_rationale: str = ""
    rebuttal: str = ""
    risk_gate_reasons: list[str] = Field(default_factory=list)
    chart_path: str = ""
    product: str = "MIS"  # MIS intraday | NRML positional (held overnight)
    strategy: str = ""  # rules-playbook strategy name
    expiry: str | None = None  # ISO date of the option legs
    exit_plan: str = ""
    max_hold_days: int | None = None  # positional time exit (sessions since entry)
    exit_days_before_expiry: int = 0  # positional: flatten at 15:00 this many days before expiry
    # structured legs for live premium tracking: {"symbol", "side", "bid", "ask", "ratio"}
    legs: list[dict[str, Any]] = Field(default_factory=list)
    entry_credit: float | None = None  # per-unit credit at bid/ask (credit structures only)
    premium_target_pct: float | None = None  # book when this fraction of credit is captured
    premium_stop_mult: float | None = None  # exit when loss >= mult x credit
    # money view of the spot exit triggers, from the legs' deltas at entry (rules advisories)
    est_pnl_at_stop_inr: float | None = None
    est_pnl_at_target_inr: float | None = None


def entry_cash_per_unit(legs: list[dict[str, Any]]) -> float | None:
    """Per-unit cash of a market entry: shorts sold at the bid (+), longs bought at the ask
    (-). Negative = net debit paid. None when a leg has no two-sided quote."""
    total = 0.0
    for leg in legs:
        bid, ask = float(leg.get("bid") or 0.0), float(leg.get("ask") or 0.0)
        if not (math.isfinite(bid) and math.isfinite(ask) and 0 < bid <= ask):
            return None
        ratio = int(leg.get("ratio", 1) or 1)
        if leg.get("side") == "SELL":
            px = bid
            total += px * ratio
        else:
            px = ask
            total -= px * ratio
        if px <= 0:
            return None
    return total


def legs_quantity(legs: list[dict[str, Any]], lots: int) -> int:
    """Units per leg for ``lots`` (every leg of a playbook structure shares one lot size)."""
    if not legs:
        return 0
    return int(legs[0].get("lot_size", 0) or 0) * max(0, lots)


def quote_spread_pct(legs: list[dict[str, Any]]) -> float | None:
    """Total bid-ask width of all legs as a % of the net premium: the cost of crossing the
    spread on entry, a proxy for how hard the structure is to fill."""
    cash = entry_cash_per_unit(legs)
    if cash is None or abs(cash) < 1e-9:
        return None
    width = sum(
        (float(leg.get("ask") or 0.0) - float(leg.get("bid") or 0.0))
        * int(leg.get("ratio", 1) or 1)
        for leg in legs
    )
    return 100.0 * width / abs(cash)


def net_delta_per_unit(legs: list[dict[str, Any]]) -> float | None:
    total = 0.0
    for leg in legs:
        d = leg.get("delta")
        if d is None:
            return None
        sign = 1.0 if leg.get("side") == "BUY" else -1.0
        total += sign * float(d) * int(leg.get("ratio", 1) or 1)
    return total


def _fmt_inr(x: float) -> str:
    return f"INR {x:+,.0f}" if x else "INR 0"


def _orders_block(advisory: StrategyAdvisory) -> list[str]:
    """Explicit limit orders per leg, net premium, real max loss and est. P&L at the exits."""
    legs = advisory.legs
    if not legs:
        return []
    qty = legs_quantity(legs, advisory.approved_lots)
    lines = [f"*Orders* (limit, `{qty}` qty per leg):"]
    for leg in legs:
        bid, ask = float(leg.get("bid") or 0.0), float(leg.get("ask") or 0.0)
        sym = leg.get("symbol", "")
        if leg.get("side") == "BUY":
            lines.append(f"  {_code(f'BUY {sym} @ <= {ask:.2f}')} (bid {bid:.2f})")
        else:
            lines.append(f"  {_code(f'SELL {sym} @ >= {bid:.2f}')} (ask {ask:.2f})")
    cash = entry_cash_per_unit(legs)
    if cash is not None and qty > 0:
        kind = "credit" if cash > 0 else "debit"
        per_unit = _code(f"{abs(cash):.2f}/unit")
        total = _code(f"INR {abs(cash) * qty:,.0f}")
        lines.append(f"Net {kind} {per_unit} = {total}")
    if any(leg.get("side") == "BUY" for leg in legs) and any(
        leg.get("side") == "SELL" for leg in legs
    ):
        lines.append(
            "Place the BUY leg(s) first, then the SELL leg(s). Never hold one leg alone: if a "
            "leg will not fill near these prices within a few minutes, exit the filled leg and "
            "skip the trade."
        )
    if advisory.est_pnl_at_stop_inr is not None or advisory.est_pnl_at_target_inr is not None:
        parts = []
        if advisory.est_pnl_at_stop_inr is not None:
            parts.append(f"at stop ~{_fmt_inr(advisory.est_pnl_at_stop_inr)}")
        if advisory.est_pnl_at_target_inr is not None:
            parts.append(f"at target ~{_fmt_inr(advisory.est_pnl_at_target_inr)}")
        lines.append("*Est. P&L* (today, from leg deltas): " + _code(" | ".join(parts)))
    wide = quote_spread_pct(legs)
    if wide is not None and wide > 10.0:
        lines.append(
            f"⚠️ *Wide quotes:* bid-ask is {wide:.0f}% of the premium. Work limit orders near "
            "mid; skip if they do not fill."
        )
    return lines


def format_strategy_advisory(advisory: StrategyAdvisory) -> str:
    """Format a crisp, human-readable Telegram message with verdict, trade, sizing, and debate.

    Free text is escaped for legacy Markdown; identifiers go inside code spans.
    """
    und = md_escape(advisory.underlying)
    header = (
        f"✅ *FINAL VERDICT: TAKE TRADE — {und}*"
        if advisory.should_trade
        else f"⛔ *FINAL VERDICT: NO TRADE — {und}*"
    )
    lines = [
        header,
        f"Regime: {_code(advisory.regime)} | Strategy: {_code(advisory.action)} "
        f"({md_escape(advisory.direction)})",
    ]
    if advisory.advisory_id is not None:
        lines.append(f"Advisory ID: `{advisory.advisory_id}` (use /status for reserved exposure)")
    if advisory.should_trade:
        rr_txt = f"{advisory.computed_rr:.2f}" if advisory.computed_rr is not None else "N/A"
        qty_txt = f" ({advisory.total_quantity} qty)" if advisory.total_quantity > 0 else ""
        lines.append(
            f"*Position Size:* `{advisory.approved_lots} lot(s)`{qty_txt} | "
            f"Scale: `{advisory.position_size_scale:.2f}x`"
        )
        max_loss = advisory.max_loss_cap_inr
        cash = entry_cash_per_unit(advisory.legs) if advisory.legs else None
        qty = legs_quantity(advisory.legs, advisory.approved_lots)
        if cash is not None and cash < 0 and qty > 0:
            max_loss = abs(cash) * qty  # a debit structure can lose at most what was paid
        naked = next((f for f in advisory.risk_flags if f.startswith("NAKED")), None)
        if naked:
            lines.append(
                f"⚠️ *Max loss: NOT CAPPED (naked).* Loss at the stop `INR {max_loss:,.0f}` | "
                f"Margin: `INR {advisory.estimated_margin_inr:,.0f}` | RR: `{rr_txt}`"
            )
            lines.append("⚠️ " + md_escape(naked.removeprefix("NAKED: ")[:220]))
        else:
            lines.append(
                f"*Max loss:* `INR {max_loss:,.0f}` (worst case at expiry) | "
                f"Margin: `INR {advisory.estimated_margin_inr:,.0f}` | RR: `{rr_txt}`"
            )
        if advisory.legs:
            lines.extend(_orders_block(advisory))
        elif advisory.legs_summary:
            lines.append("*Trade Legs:* " + _code(", ".join(advisory.legs_summary)))
        levels: list[str] = []
        if advisory.invalidation_low is not None:
            levels.append(f"SL Low: {advisory.invalidation_low:.2f}")
        if advisory.invalidation_high is not None:
            levels.append(f"SL High: {advisory.invalidation_high:.2f}")
        if advisory.target_price is not None:
            levels.append(f"Target: {advisory.target_price:.2f}")
        if levels:
            when = "15:15 close" if advisory.strategy.startswith("SWING_TREND") else "5-min close"
            lines.append(f"*Exit triggers (spot, {when}):* " + _code(" | ".join(levels)))
        if advisory.entry_credit is not None and advisory.entry_credit > 0:
            credit = advisory.entry_credit
            prem = [f"credit ~{credit:.2f}/unit"]
            if advisory.premium_target_pct is not None:
                book_at = credit * (1 - advisory.premium_target_pct)
                prem.append(f"book when cost to close <= {book_at:.2f}")
            if advisory.premium_stop_mult is not None:
                prem.append(f"stop when >= {credit * (1 + advisory.premium_stop_mult):.2f}")
            lines.append("*Premium:* " + _code(" | ".join(prem)))
        if advisory.product == "NRML":
            lines.append(
                f"*Holding:* `POSITIONAL (NRML)` — carry overnight; expiry {_code(advisory.expiry)}"
            )
        if advisory.exit_plan:
            lines.append(f"*Exit Plan:* {md_escape(advisory.exit_plan[:260])}")
    elif advisory.risk_gate_reasons:
        lines.append(
            "*Risk Gate Blocked:* " + md_escape("; ".join(advisory.risk_gate_reasons)[:250])
        )

    if advisory.strategy:
        lines.append(
            f"*Setup:* {_code(advisory.strategy)} — {md_escape(advisory.initial_thesis[:220])}"
        )
        if advisory.counter_argument:
            lines.append(f"*Checklist:* {md_escape(advisory.counter_argument[:220])}")
        for flag in advisory.risk_flags:
            if flag.startswith("MIN_LOT"):
                lines.append("⚠️ *Sizing:* " + md_escape(flag.removeprefix("MIN_LOT: ")[:220]))
        return "\n".join(lines)
    return "\n".join(lines)


class AlertNotifier(ABC):
    """Notification interface for alerts and Telegram strategy advisories."""

    @abstractmethod
    async def send_alert(self, title: str, body: str, urgent: bool = False) -> None:
        """Send an operational or system alert."""

    async def send_strategy_advisory(self, advisory: StrategyAdvisory) -> None:
        """Send a Telegram strategy decision (TAKE TRADE or NO TRADE)."""
        await self.send_alert(
            f"Strategy Advisory: {advisory.underlying}",
            format_strategy_advisory(advisory),
            urgent=False,
        )


class NullNotifier(AlertNotifier):
    """In-memory notifier for offline Historical Replay and unit tests."""

    def __init__(self) -> None:
        self.alerts: list[tuple[str, str, bool]] = []
        self.advisories: list[StrategyAdvisory] = []

    async def send_alert(self, title: str, body: str, urgent: bool = False) -> None:
        self.alerts.append((title, body, urgent))

    async def send_strategy_advisory(self, advisory: StrategyAdvisory) -> None:
        self.advisories.append(advisory)


class TelegramNotifier(AlertNotifier):
    """Pure-httpx Telegram Bot client with strict chat_id authorization."""

    def __init__(
        self,
        config: TelegramConfig,
        bot_token: str | None = None,
        chat_id: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.bot_token = bot_token if bot_token is not None else os.getenv(config.bot_token_env, "")
        self.chat_id = str(chat_id if chat_id is not None else os.getenv(config.chat_id_env, ""))
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=15.0)
        self.max_attempts = 3
        self.retry_backoff_seconds = 2.0

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def is_authorized(self, chat_id: str | int) -> bool:
        return bool(self.chat_id) and str(chat_id).strip() == self.chat_id.strip()

    def _api_url(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}/{method}"

    def _ready(self) -> bool:
        return bool(self.config.enabled and self.bot_token and self.chat_id)

    async def _post(self, method: str, at_most_once: bool = False, **kwargs: Any) -> httpx.Response:
        """POST with retries on network errors, 429 (retry_after) and 5xx.

        ``at_most_once``: retry only when Telegram surely did not take the message (no
        connection was made, or HTTP 429). A read timeout or a 5xx may come after Telegram
        delivered it, so those raise instead of sending a second copy."""
        last_exc: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                resp = await self._client.post(self._api_url(method), **kwargs)
            except httpx.HTTPError as exc:
                if at_most_once and not isinstance(exc, _NOT_SENT_ERRORS):
                    raise
                last_exc = exc
                await asyncio.sleep(self.retry_backoff_seconds * (attempt + 1))
                continue
            if at_most_once and resp.status_code >= 500:
                resp.raise_for_status()
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = 0.0
                try:
                    retry_after = float(resp.json().get("parameters", {}).get("retry_after", 0))
                except Exception:
                    retry_after = 0.0
                last_exc = httpx.HTTPStatusError(
                    f"Telegram {method} HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
                await asyncio.sleep(
                    min(30.0, max(retry_after, self.retry_backoff_seconds * (attempt + 1)))
                )
                continue
            return resp
        assert last_exc is not None
        raise last_exc

    async def _send_text(
        self, text: str, parse_mode: str | None = "Markdown", at_most_once: bool = False
    ) -> None:
        """sendMessage; if Telegram rejects the Markdown (HTTP 400), resend as plain text."""
        text = text[:4000]
        payload: dict[str, Any] = {"chat_id": self.chat_id, "text": text}
        if parse_mode:
            payload["parse_mode"] = parse_mode
        resp = await self._post("sendMessage", at_most_once=at_most_once, json=payload)
        if resp.status_code == 400 and parse_mode:
            logger.warning("Telegram rejected Markdown (%s); resending as plain text", resp.text)
            resp = await self._post(
                "sendMessage",
                at_most_once=at_most_once,
                json={"chat_id": self.chat_id, "text": text},
            )
        resp.raise_for_status()

    async def send_alert(self, title: str, body: str, urgent: bool = False) -> None:
        if not self._ready():
            return
        prefix = "🚨 " if urgent else "ℹ️ "
        await self._send_text(f"{prefix}*{md_escape(title)}*\n{body}")

    async def send_plain(self, text: str) -> None:
        """Unformatted message (operator command replies, JSON status)."""
        if not self._ready():
            return
        await self._send_text(text, parse_mode=None)

    async def send_strategy_advisory(self, advisory: StrategyAdvisory) -> None:
        if not self._ready():
            return
        text = format_strategy_advisory(advisory)
        chart = Path(advisory.chart_path) if advisory.chart_path else None
        if chart is not None and chart.exists():
            short_caption = (
                f"{'✅ TAKE TRADE' if advisory.should_trade else '⛔ NO TRADE'} — "
                f"{advisory.underlying} ({advisory.action})"
            )
            try:
                photo_resp = await self._post(
                    "sendPhoto",
                    data={"chat_id": self.chat_id, "caption": short_caption},
                    files={"photo": (chart.name, chart.read_bytes(), "image/png")},
                )
                photo_resp.raise_for_status()
            except Exception as exc:  # the text advisory below is what matters
                logger.warning("Telegram chart upload failed: %s", exc)
        # an entry is sent at most once: if delivery is uncertain the orchestrator keeps it
        # ENTRY_UNCONFIRMED and tells the operator, rather than risk a duplicate trade card
        await self._send_text(text, at_most_once=True)

    async def handle_incoming(
        self,
        chat_id: str | int,
        payload: str,
        handlers: dict[str, Callable[..., Awaitable[Any] | Any]],
    ) -> str:
        """Authorize sender chat_id and dispatch Telegram operator commands."""
        if not self.is_authorized(chat_id):
            return "UNAUTHORIZED"

        cmd = payload.strip()
        parts = cmd.lstrip("/").split() if cmd else []
        # in groups Telegram sends "/status@MyBot": drop the bot mention
        key = parts[0].split("@", 1)[0].lower() if parts else ""
        if key in {"took", "closed"}:
            fn = handlers.get(key)
            if fn is None:
                return f"No handler registered for /{key}"
            arg = " ".join(parts[1:]) if len(parts) > 1 else None
            res = fn(arg)
            if hasattr(res, "__await__"):
                res = await res
            return str(res)
        if key in {"status", "pause", "resume"}:
            fn = handlers.get(key)
            if fn is None:
                return f"No handler registered for /{key}"
            res = fn()
            if hasattr(res, "__await__"):
                res = await res
            return str(res)

        return f"Unknown command: {cmd}"
