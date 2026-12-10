"""Shadow books: scored on the live cycle's data with live entry/exit rules, never alerted,
and unable to disturb the live book."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from test_live_rules_cycle_e2e import NOW, FakeUpstox

from ai_automator.config import AppConfig, ShadowBookConfig
from ai_automator.data.provider import IST
from ai_automator.execution_models import QuoteTick
from ai_automator.interfaces.telegram import TelegramNotifier
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
from ai_automator.runtime.shadow import shadow_report


def _orch(tmp_path: Path, sent: list[str], books: list[dict]) -> TradingEngineOrchestrator:
    cfg = AppConfig()
    cfg.runtime.rules_symbols = ["NIFTY"]
    cfg.runtime.rules_strategies = ["SWING_CREDIT"]
    cfg.runtime.shadow_books = [ShadowBookConfig(**b) for b in books]
    cfg.runtime.shadow_dir = str(tmp_path / "shadow")
    cfg.telegram.enabled = True
    cfg.storage.sqlite_path = str(tmp_path / "state.db")
    cfg.storage.events_path = str(tmp_path / "none.yaml")
    cfg.risk.max_risk_per_trade_pct = 7.0
    cfg.risk.max_daily_drawdown_pct = 10.5
    cfg.risk.min_credit_risk_reward = 0.10
    cfg.risk.max_charges_to_reward_pct = 20.0
    cfg.risk.max_correlated_positions = 10
    cfg.risk.max_swing_positions = 10

    def tg(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["text"])
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(tg))
    return TradingEngineOrchestrator(
        config=cfg,
        provider=FakeUpstox(),
        risk_gate=RiskGate(cfg.risk, cfg.collateral, cfg.execution),
        risk_store=RiskStateStore(cfg.storage.sqlite_path),
        notifier=TelegramNotifier(cfg.telegram, bot_token="t", chat_id="1", client=client),
    )


def _rows(db: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


BOOKS = [
    {"name": "SC_COPY", "strategies": ["SWING_CREDIT"]},
    {"name": "SC_NEVER", "strategies": ["SWING_CREDIT"], "params": {"sc_min_iv": 99.0}},
]


@pytest.mark.asyncio
async def test_shadow_book_enters_and_exits_silently(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _orch(tmp_path, sent, BOOKS)
    res = await orch.run_decision_cycle(now_ist=NOW)

    # live is unchanged: one SWING_CREDIT alert, one Telegram message, one tracked trade
    assert [a.strategy for a in res.advisories] == ["SWING_CREDIT"]
    assert len(sent) == 1
    assert len(orch.advisory_tracker.get_open_tracked()) == 1
    assert any(n.startswith("shadow SC_COPY: NIFTY SWING_CREDIT") for n in res.notes)

    copy_db = tmp_path / "shadow" / "SC_COPY.db"
    never_db = tmp_path / "shadow" / "SC_NEVER.db"
    (shadow_trade,) = orch.shadow.books[0].tracker.get_open_tracked()  # type: ignore[union-attr]
    live_trade = orch.advisory_tracker.get_open_tracked()[0]
    assert shadow_trade.legs == live_trade.legs  # same data, same rules -> same trade
    assert shadow_trade.approved_lots == live_trade.approved_lots
    assert _rows(copy_db, "SELECT status, same_as_live FROM shadow_signals") == [("OPENED", 1)]
    assert _rows(never_db, "SELECT COUNT(*) FROM shadow_signals") == [(0,)]

    # the next cycle neither re-enters the shadow book nor alerts again
    # (the fake feed has no quotes for the live legs, so live entries are blocked from 15:00
    # and live tells the trader once with ENTRIES BLOCKED; that is not a trade alert)
    again = await orch.run_decision_cycle(now_ist=NOW + timedelta(minutes=15))
    assert again.advisories == []
    assert len([m for m in sent if "ENTRIES BLOCKED" not in m]) == 1
    assert len(_rows(copy_db, "SELECT * FROM tracked_advisories")) == 1

    # premium target next morning: live alerts (and waits for /closed); shadow closes itself
    for leg in shadow_trade.legs:
        orch.provider.quotes[leg["symbol"]] = QuoteTick(  # type: ignore[attr-defined]
            symbol=leg["symbol"], bid=0.05, ask=0.05, ltp=0.05
        )
    nxt = datetime(2026, 11, 27, 10, 0, 10, tzinfo=IST)
    alerts = await orch.check_advisory_alerts(nxt)
    assert [a.advisory_id for a in alerts] == [live_trade.advisory_id]
    # only the live exit alert went to Telegram (the fake feed has no 5m bars for this day,
    # so live also sends its usual one-off EXIT MONITORING BLIND warning)
    trade_msgs = [
        m for m in sent if "EXIT MONITORING BLIND" not in m and "ENTRIES BLOCKED" not in m
    ]
    assert len(trade_msgs) == 2 and "PREMIUM TARGET" in trade_msgs[-1]
    assert orch.advisory_tracker.get_advisory(live_trade.advisory_id).status == "EXIT_REQUESTED"
    ((status, outcome, reason, pnl),) = _rows(
        copy_db, "SELECT status, outcome, exit_reason, est_pnl_inr FROM tracked_advisories"
    )
    assert (status, outcome, reason) == ("CLOSED", "WIN", "PREMIUM_TARGET") and pnl > 0
    assert _rows(copy_db, "SELECT COUNT(*) FROM advisory_alert_outbox WHERE delivered = 0") == [
        (0,)
    ]

    report = shadow_report(tmp_path / "shadow")
    copy_line = next(line for line in report.splitlines() if line.startswith("SC_COPY"))
    assert copy_line.split()[1:3] == ["1", "100"]  # one closed trade, 100% wins
    assert copy_line.split("|")[1].split()[0] == "0"  # ...the live trade, so no extra trades
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_shadow_failures_never_touch_the_live_book(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _orch(tmp_path, sent, BOOKS[:1])
    book = orch.shadow.books[0]  # type: ignore[union-attr]

    def boom(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")

    book.tracker.record_advisory = boom  # type: ignore[method-assign]
    res = await orch.run_decision_cycle(now_ist=NOW)
    assert [a.strategy for a in res.advisories] == ["SWING_CREDIT"] and len(sent) == 1

    async def broken_exits(now, spots):
        raise RuntimeError("shadow exit bug")

    orch.shadow.check_exits = broken_exits  # type: ignore[union-attr,method-assign]
    await orch.check_advisory_alerts(NOW + timedelta(minutes=1))  # must not raise
    await orch.notifier.close()


def test_no_shadow_books_means_no_shadow_runner(tmp_path: Path) -> None:
    orch = _orch(tmp_path, [], [])
    assert orch.shadow is None
    assert not (tmp_path / "shadow").exists()


def test_shadow_book_config_is_validated() -> None:
    with pytest.raises(ValidationError):
        ShadowBookConfig(name="X", strategies=["NO_SUCH_STRATEGY"])
    with pytest.raises(ValidationError):
        ShadowBookConfig(name="X", strategies=["SWING_CREDIT"], params={"sc_typo": 1})
    with pytest.raises(ValidationError):
        ShadowBookConfig(name="X", strategies=["SWING_CREDIT"], params={"enabled": ["A"]})
    with pytest.raises(ValidationError):
        ShadowBookConfig(name="bad name", strategies=["SWING_CREDIT"])


@pytest.mark.asyncio
async def test_shadow_respects_the_live_positional_send_cutoff(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _orch(tmp_path, sent, BOOKS[:1])
    orch.config.runtime.positional_entry_send_cutoff_ist = "15:22"
    orch.wall_clock = lambda: NOW.replace(hour=15, minute=25)  # a slow, late cycle
    res = await orch.run_decision_cycle(now_ist=NOW)
    assert res.advisories == [] and sent == []
    db = tmp_path / "shadow" / "SC_COPY.db"
    assert _rows(db, "SELECT COUNT(*) FROM tracked_advisories") == [(0,)]
    assert _rows(db, "SELECT status, reason FROM shadow_signals") == [("GATE", "past 15:22 cutoff")]
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_shadow_books_still_score_while_live_is_paused(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _orch(tmp_path, sent, BOOKS)
    orch.paused_entries = True
    res = await orch.run_decision_cycle(now_ist=NOW)
    assert res.advisories == [] and sent == []  # live sends nothing
    assert res.notes[0] == "Advisory cycles paused by operator"
    assert any(n.startswith("shadow SC_COPY: NIFTY SWING_CREDIT") for n in res.notes)
    copy_db = tmp_path / "shadow" / "SC_COPY.db"
    assert _rows(copy_db, "SELECT status, same_as_live FROM shadow_signals") == [("OPENED", 0)]
    await orch.notifier.close()
