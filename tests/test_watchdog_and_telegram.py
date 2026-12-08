"""Tests for FeedWatchdog (08:55 ping, >30s outage) and Telegram advisory notifications."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest

from ai_automator.config import RuntimeConfig, TelegramConfig
from ai_automator.data.provider import IST
from ai_automator.interfaces.telegram import (
    StrategyAdvisory,
    TelegramNotifier,
    format_strategy_advisory,
)
from ai_automator.runtime.watchdog import FeedWatchdog


def test_watchdog_premarket_disconnect_and_recovery() -> None:
    wd = FeedWatchdog(RuntimeConfig(premarket_ping_ist="08:55", feed_disconnect_alert_seconds=30))
    t_early = datetime(2026, 11, 26, 8, 50, tzinfo=IST)
    assert wd.evaluate(t_early, feed_ok=True) == []

    # 08:55 pre-market check fires once per day
    t_ping = datetime(2026, 11, 26, 8, 55, tzinfo=IST)
    ev1 = wd.evaluate(t_ping, feed_ok=True)
    assert [e.kind for e in ev1] == ["PREMARKET_CHECK"]
    assert wd.evaluate(t_ping + timedelta(minutes=1), feed_ok=True) == []

    # Brief 10s glitch does not fire disconnect alert
    t_fail = datetime(2026, 11, 26, 10, 0, 0, tzinfo=IST)
    assert wd.evaluate(t_fail, feed_ok=False) == []
    assert wd.evaluate(t_fail + timedelta(seconds=10), feed_ok=False) == []

    # Reaching >=30s fires FEED_DISCONNECTED once
    ev_disc = wd.evaluate(t_fail + timedelta(seconds=31), feed_ok=False)
    assert [e.kind for e in ev_disc] == ["FEED_DISCONNECTED"]
    assert wd.evaluate(t_fail + timedelta(seconds=45), feed_ok=False) == []

    # Feed returns -> FEED_RECOVERED fires
    ev_rec = wd.evaluate(t_fail + timedelta(seconds=60), feed_ok=True)
    assert [e.kind for e in ev_rec] == ["FEED_RECOVERED"]


@pytest.mark.asyncio
async def test_telegram_notifier_auth_and_commands() -> None:
    requests_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.url.path, request.content.decode("utf-8", errors="ignore")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    notifier = TelegramNotifier(
        config=TelegramConfig(enabled=True),
        bot_token="fake-token",
        chat_id="999001",
        client=client,
    )

    await notifier.send_alert("Feed Alert", "Upstox disconnected", urgent=True)
    assert any(path.endswith("/sendMessage") for path, _ in requests_seen)

    # Unauthorized chat_id rejected
    unauth = await notifier.handle_incoming("111111", "/pause", {"pause": lambda: "paused"})
    assert unauth == "UNAUTHORIZED"

    # Authorized /pause command
    res_pause = await notifier.handle_incoming("999001", "/pause", {"pause": lambda: "paused"})
    assert res_pause == "paused"
    # P&L confirmation takes an exact ID and signed rupee amount; authorization first.
    confirmations = []
    handlers = {"closed": lambda args: confirmations.append(args) or "confirmed"}
    assert await notifier.handle_incoming("111111", "/closed 12 -2600", handlers) == "UNAUTHORIZED"
    assert confirmations == []
    assert await notifier.handle_incoming("999001", "/closed 12 -2600", handlers) == "confirmed"
    assert confirmations == ["12 -2600"]
    # group chats (negative ids) address commands as /cmd@BotName
    group = TelegramNotifier(TelegramConfig(enabled=True), bot_token="t", chat_id="-1001234")
    assert (
        await group.handle_incoming(-1001234, "/pause@MyAlertsBot", {"pause": lambda: "ok"}) == "ok"
    )
    await group.close()
    await client.aclose()


@pytest.mark.asyncio
async def test_telegram_strategy_advisory_formatting_and_dispatch(tmp_path: Path) -> None:
    requests_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.url.path, request.content.decode("utf-8", errors="ignore")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 2}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    notifier = TelegramNotifier(
        config=TelegramConfig(enabled=True),
        bot_token="fake-token",
        chat_id="999001",
        client=client,
    )
    now = datetime(2026, 11, 26, 10, 30, tzinfo=IST)
    chart = tmp_path / "nifty_adv.png"
    chart.write_bytes(b"png-bytes")

    take_adv = StrategyAdvisory(
        timestamp=now,
        regime="TRENDING_BULL",
        underlying="NIFTY",
        should_trade=True,
        verdict_label="TAKE_TRADE",
        action="DEBIT_SPREAD",
        direction="BULLISH",
        legs_summary=["BUY NIFTY_24000_CE @ 150.00", "SELL NIFTY_24200_CE @ 70.00"],
        approved_lots=4,
        total_quantity=100,
        position_size_scale=0.75,
        max_loss_cap_inr=8000.0,
        estimated_margin_inr=100_000.0,
        computed_rr=1.5,
        invalidation_low=23960.0,
        target_price=24200.0,
        strategy="TREND_ORB",
        initial_thesis="15m BOS bull call spread",
        counter_argument="24200 Call OI wall nearby",
        final_decision_rationale="Rules playbook TREND_ORB",
        chart_path=str(chart),
    )
    formatted = format_strategy_advisory(take_adv)
    assert "TAKE TRADE — NIFTY" in formatted
    assert "4 lot(s)" in formatted
    assert "0.75x" in formatted
    assert "*Setup:* `TREND_ORB`" in formatted
    assert "*Checklist:*" in formatted
    assert "AI #" not in formatted

    await notifier.send_strategy_advisory(take_adv)
    assert any(path.endswith("/sendPhoto") for path, _ in requests_seen)

    no_trade_adv = StrategyAdvisory(
        timestamp=now,
        regime="CHOPPY",
        underlying="NIFTY",
        should_trade=False,
        verdict_label="NO_TRADE_AFTER_DEBATE",
        action="BUY_OPTION",
        direction="BULLISH",
        initial_thesis="Early breakout attempt",
        counter_argument="Extended 2.6 ATR above VWAP before event",
        final_decision_rationale="Standing down after counter-argument",
    )
    await notifier.send_strategy_advisory(no_trade_adv)
    assert any(path.endswith("/sendMessage") and "NO TRADE" in body for path, body in requests_seen)
    await client.aclose()
