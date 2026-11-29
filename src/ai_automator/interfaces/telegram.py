"""Telegram Bot API alerts, chart approvals, and authorized command dispatch."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from ai_automator.config import TelegramConfig


class StrategyAdvisory(BaseModel):
    """Structured final strategy broadcast sent via Telegram in advisory mode."""

    timestamp: datetime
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
    strategy: str = ""  # rules-playbook strategy name (empty for AI advisories)
    expiry: str | None = None  # ISO date of the option legs
    exit_plan: str = ""
    max_hold_days: int | None = None  # positional time exit (sessions since entry)
    exit_days_before_expiry: int = 0  # positional: flatten at 15:00 this many days before expiry


def format_strategy_advisory(advisory: StrategyAdvisory) -> str:
    """Format a crisp, human-readable Telegram message with verdict, trade, sizing, and debate."""
    header = (
        f"✅ *FINAL VERDICT: TAKE TRADE — {advisory.underlying}*"
        if advisory.should_trade
        else f"⛔ *FINAL VERDICT: NO TRADE — {advisory.underlying}*"
    )
    lines = [
        header,
        f"Regime: `{advisory.regime}` | Strategy: `{advisory.action}` ({advisory.direction})",
    ]
    if advisory.should_trade:
        rr_txt = f"{advisory.computed_rr:.2f}" if advisory.computed_rr is not None else "N/A"
        qty_txt = f" ({advisory.total_quantity} qty)" if advisory.total_quantity > 0 else ""
        lines.append(
            f"*Position Size:* `{advisory.approved_lots} lot(s)`{qty_txt} | "
            f"Scale: `{advisory.position_size_scale:.2f}x`"
        )
        lines.append(
            f"*Risk Cap:* `INR {advisory.max_loss_cap_inr:.0f}` | "
            f"Margin: `INR {advisory.estimated_margin_inr:.0f}` | RR: `{rr_txt}`"
        )
        if advisory.legs_summary:
            lines.append("*Trade Legs:* `" + ", ".join(advisory.legs_summary) + "`")
        levels: list[str] = []
        if advisory.invalidation_low is not None:
            levels.append(f"SL Low: {advisory.invalidation_low:.2f}")
        if advisory.invalidation_high is not None:
            levels.append(f"SL High: {advisory.invalidation_high:.2f}")
        if advisory.target_price is not None:
            levels.append(f"Target: {advisory.target_price:.2f}")
        if levels:
            lines.append("*Levels:* `" + " | ".join(levels) + "`")
        if advisory.product == "NRML":
            lines.append(
                f"*Holding:* `POSITIONAL (NRML)` — carry overnight; expiry `{advisory.expiry}`"
            )
        if advisory.exit_plan:
            lines.append(f"*Exit Plan:* {advisory.exit_plan[:220]}")
    elif advisory.risk_gate_reasons:
        lines.append("*Risk Gate Blocked:* " + "; ".join(advisory.risk_gate_reasons)[:250])

    if advisory.strategy:
        lines.append(f"*Setup ({advisory.strategy}):* {advisory.initial_thesis[:220]}")
        if advisory.counter_argument:
            lines.append(f"*Checklist:* {advisory.counter_argument[:220]}")
        return "\n".join(lines)
    if advisory.initial_thesis:
        lines.append(f"*AI #1 Initial Idea:* {advisory.initial_thesis[:220]}")
    if advisory.counter_argument:
        flags = f" [Flags: {', '.join(advisory.risk_flags[:3])}]" if advisory.risk_flags else ""
        lines.append(f"*AI #2 Counter-Argument:* {advisory.counter_argument[:220]}{flags}")
    if advisory.rebuttal:
        lines.append(f"*AI #1 Rebuttal:* {advisory.rebuttal[:200]}")
    if advisory.final_decision_rationale:
        lines.append(f"*AI #1 Final Call:* {advisory.final_decision_rationale[:240]}")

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

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def is_authorized(self, chat_id: str | int) -> bool:
        return bool(self.chat_id) and str(chat_id).strip() == self.chat_id.strip()

    def _api_url(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self.bot_token}/{method}"

    async def send_alert(self, title: str, body: str, urgent: bool = False) -> None:
        if not self.config.enabled or not self.bot_token or not self.chat_id:
            return
        prefix = "🚨 " if urgent else "ℹ️ "
        text = f"{prefix}*{title}*\n{body}"
        resp = await self._client.post(
            self._api_url("sendMessage"),
            json={
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "Markdown",
            },
        )
        resp.raise_for_status()

    async def send_strategy_advisory(self, advisory: StrategyAdvisory) -> None:
        if not self.config.enabled or not self.bot_token or not self.chat_id:
            return
        text = format_strategy_advisory(advisory)
        chart = Path(advisory.chart_path) if advisory.chart_path else None
        if chart is not None and chart.exists():
            if len(text) <= 1000:
                resp = await self._client.post(
                    self._api_url("sendPhoto"),
                    data={
                        "chat_id": self.chat_id,
                        "caption": text,
                        "parse_mode": "Markdown",
                    },
                    files={"photo": (chart.name, chart.read_bytes(), "image/png")},
                )
                resp.raise_for_status()
                return
            short_caption = (
                f"{'✅ TAKE TRADE' if advisory.should_trade else '⛔ NO TRADE'} — "
                f"{advisory.underlying} ({advisory.action})"
            )
            photo_resp = await self._client.post(
                self._api_url("sendPhoto"),
                data={
                    "chat_id": self.chat_id,
                    "caption": short_caption,
                },
                files={"photo": (chart.name, chart.read_bytes(), "image/png")},
            )
            photo_resp.raise_for_status()

        resp = await self._client.post(
            self._api_url("sendMessage"),
            json={
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "Markdown",
            },
        )
        resp.raise_for_status()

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
        key = parts[0].lower() if parts else ""
        if key == "took":
            fn = handlers.get("took")
            if fn is None:
                return "No handler registered for /took"
            arg = parts[1] if len(parts) > 1 else None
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
