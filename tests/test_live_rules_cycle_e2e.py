"""End-to-end live rules path: provider -> playbook -> RiskGate -> Telegram -> tracker -> exits."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from ai_automator.backtest.daily_market import bs_price
from ai_automator.config import AppConfig
from ai_automator.data.provider import IST, MarketDataProvider
from ai_automator.execution_models import QuoteTick
from ai_automator.interfaces.telegram import TelegramNotifier
from ai_automator.models import OptionChainSnapshot, OptionContract, OptionType
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator

NOW = datetime(2026, 11, 26, 14, 45, 25, tzinfo=IST)  # Thursday, positional entry window
SPOT = 24_000.0
EXPIRIES = [date(2026, 11, 30), date(2026, 12, 8), date(2026, 12, 29)]


def _intraday(days: list[date], minutes: int, until: datetime) -> pd.DataFrame:
    rows, idx = [], []
    for d in days:
        t = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST)
        while t.time() < datetime(2000, 1, 1, 15, 30).time() and t < until:
            k = len(idx)
            px = SPOT + 15.0 * math.sin(k / 7.0)
            rows.append(dict(open=px - 2, high=px + 8, low=px - 8, close=px + 1, volume=0, oi=0))
            idx.append(t)
            t += timedelta(minutes=minutes)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx))


class FakeUpstox(MarketDataProvider):
    mode = "fake"

    def __init__(self) -> None:
        days = [d.date() for d in pd.bdate_range(end=NOW.date(), periods=12)]
        self.frames = {
            "5m": _intraday(days, 5, NOW),
            "15m": _intraday(days, 15, NOW),
            "1h": _intraday(days, 60, NOW),
        }
        rng = np.random.default_rng(3)
        didx = pd.bdate_range(end=NOW.date() - timedelta(days=1), periods=300, tz=IST)
        closes = SPOT * np.exp(np.cumsum(rng.normal(0, 0.008, len(didx))) * 0.15)
        closes = closes / closes[-1] * SPOT
        self.frames["1d"] = pd.DataFrame(
            dict(
                open=closes, high=closes * 1.006, low=closes * 0.994, close=closes, volume=0, oi=0
            ),
            index=didx + pd.Timedelta(hours=9, minutes=15),
        )
        self.quotes: dict[str, QuoteTick] = {}

    async def get_fno_universe(self):
        return []

    async def get_candles(self, symbol, timeframe, limit=200, as_of=None):
        df = self.frames[str(timeframe)]
        return df[df.index <= (as_of or NOW)].tail(limit)

    async def get_available_expiries(self, underlying, as_of=None):
        return list(EXPIRIES)

    async def get_option_chain(self, underlying, expiry, as_of=None):
        t = max(1, (expiry - NOW.date()).days) / 365.0
        contracts = []
        for k in np.arange(22_000, 26_050, 50):
            for ot in (OptionType.CE, OptionType.PE):
                px = max(0.5, bs_price(SPOT, float(k), t, 0.15, ot == OptionType.CE))
                contracts.append(
                    OptionContract(
                        symbol=f"NIFTY {int(k)} {ot.value} {expiry:%d %b %y}".upper(),
                        underlying="NIFTY",
                        expiry=expiry,
                        strike=float(k),
                        option_type=ot,
                        ltp=round(px, 2),
                        bid=px * 0.9975,
                        ask=px * 1.0025,
                        oi=100_000,
                        volume=10_000,
                        iv=15.0,
                        lot_size=65,
                    )
                )
        return OptionChainSnapshot(
            underlying="NIFTY", spot_price=SPOT, timestamp=NOW, expiry=expiry, contracts=contracts
        )

    async def get_market_breadth(self, as_of=None):
        return None

    async def ping(self) -> bool:
        return True

    async def get_quotes(self, symbols):
        return {s: self.quotes[s] for s in symbols if s in self.quotes}


@pytest.mark.asyncio
async def test_rules_cycle_sends_tracks_and_exits_on_premium(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.runtime.rules_symbols = ["NIFTY"]
    cfg.telegram.enabled = True
    cfg.storage.sqlite_path = str(tmp_path / "state.db")
    cfg.storage.events_path = str(tmp_path / "none.yaml")
    cfg.risk.max_risk_per_trade_pct = 7.0
    cfg.risk.max_daily_drawdown_pct = 10.5
    cfg.risk.min_credit_risk_reward = 0.10
    cfg.risk.max_charges_to_reward_pct = 20.0
    cfg.risk.max_correlated_positions = 10
    cfg.risk.max_swing_positions = 10

    sent: list[str] = []

    def tg(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["text"])
        return httpx.Response(200, json={"ok": True})

    client = httpx.AsyncClient(transport=httpx.MockTransport(tg))
    provider = FakeUpstox()
    orch = TradingEngineOrchestrator(
        config=cfg,
        provider=provider,
        risk_gate=RiskGate(cfg.risk, cfg.collateral, cfg.execution),
        risk_store=RiskStateStore(cfg.storage.sqlite_path),
        notifier=TelegramNotifier(cfg.telegram, bot_token="t", chat_id="1", client=client),
    )

    res = await orch.run_decision_cycle(now_ist=NOW)
    strategies = {a.strategy for a in res.advisories}
    assert "SWING_CREDIT" in strategies, res.notes
    assert len(sent) == len(res.advisories)
    tracked = {a.strategy: a for a in orch.advisory_tracker.get_open_tracked()}
    swing = tracked["SWING_CREDIT"]
    assert swing.tracks_premium and swing.product == "NRML" and swing.expiry == EXPIRIES[0]
    assert swing.estimated_margin_inr > 0

    # a second cycle must not re-send the same books (duplicate lock + one-shot memory)
    again = await orch.run_decision_cycle(now_ist=NOW + timedelta(minutes=15))
    assert again.advisories == []

    # ...and a restarted daemon (fresh engine memory) does not either
    orch.rules_engine._day = None  # type: ignore[union-attr]
    again = await orch.run_decision_cycle(now_ist=NOW + timedelta(minutes=30))
    assert again.advisories == []

    # Missing today's spot must not suppress premium exits; no spot stop is inferred
    # from yesterday's close. Telegram failure must survive a fresh orchestrator.
    for leg in swing.legs:
        provider.quotes[leg["symbol"]] = QuoteTick(
            symbol=leg["symbol"], bid=0.05, ask=0.05, ltp=0.05
        )
    nxt = datetime(2026, 11, 27, 10, 0, 10, tzinfo=IST)
    # Telegram down: the exit alert is kept and re-sent on the next check, not lost
    fail = {"on": True}
    real_handler = tg

    def flaky(request: httpx.Request) -> httpx.Response:
        if fail["on"]:
            return httpx.Response(400, json={"ok": False})
        return real_handler(request)

    orch.notifier._client = httpx.AsyncClient(transport=httpx.MockTransport(flaky))
    n_before = len(sent)
    alerts = await orch.check_advisory_alerts(nxt)
    assert any(
        a.title.startswith("PREMIUM TARGET") and a.advisory_id == swing.advisory_id for a in alerts
    )
    assert len(sent) == n_before and orch.advisory_tracker.pending_alerts()
    assert orch.advisory_tracker.get_advisory(swing.advisory_id).status == "EXIT_REQUESTED"
    assert any(p.plan_id == f"ADV-{swing.advisory_id}" for p in orch._tracked_as_positions(nxt))
    state = orch.risk_store.load_daily_state(nxt.date())
    assert state.realized_pnl_inr == 0 and state.symbol_attempts == {}

    restarted = _rules_orch(tmp_path, sent)
    restarted.wall_clock = lambda: nxt
    # Retry from SQLite, not the previous process's in-memory retry list.
    await restarted.check_advisory_alerts(nxt + timedelta(seconds=30))
    assert len(sent) == n_before + len(alerts)
    assert not restarted.advisory_tracker.pending_alerts()
    blocked = await restarted.run_decision_cycle(nxt)
    assert not blocked.advisories and "unresolved" in blocked.notes[0]
    # Even a premium target is not a realized win; actual NET broker P&L decides.
    for alert in alerts:
        assert "Confirmed" in restarted.confirm_advisory_close(f"{alert.advisory_id} -2600")
        assert "already closed" in restarted.confirm_advisory_close(f"{alert.advisory_id} 9999")
    state = restarted.risk_store.load_daily_state(nxt.date())
    assert state.symbol_attempts.get("NIFTY", 0) == len(alerts)
    assert state.realized_pnl_inr == -2600 * len(alerts)
    assert state.consecutive_losses == len(alerts)
    assert restarted.advisory_tracker.get_advisory(swing.advisory_id).outcome == "LOSS"
    await restarted.notifier.close()
    await orch.notifier._client.aclose()
    await client.aclose()


@pytest.mark.asyncio
async def test_stop_on_a_later_day_survives_day_roll_for_checklist_c4(tmp_path: Path) -> None:
    from ai_automator.interfaces.telegram import StrategyAdvisory

    cfg = AppConfig()
    cfg.storage.sqlite_path = str(tmp_path / "s.db")
    cfg.storage.events_path = str(tmp_path / "none.yaml")
    provider = FakeUpstox()
    orch = TradingEngineOrchestrator(
        config=cfg,
        provider=provider,
        risk_gate=RiskGate(cfg.risk, cfg.collateral, cfg.execution),
        risk_store=RiskStateStore(cfg.storage.sqlite_path),
    )
    orch.advisory_tracker.record_advisory(
        StrategyAdvisory(
            timestamp=NOW - timedelta(days=1),  # opened Wednesday
            regime="SWING_CREDIT",
            underlying="NIFTY",
            should_trade=True,
            verdict_label="TAKE_TRADE",
            action="CREDIT_SPREAD",
            direction="BULLISH",
            approved_lots=1,
            invalidation_low=SPOT + 100.0,  # spot is already below the short put
            product="NRML",
            strategy="SWING_CREDIT",
            expiry="2026-12-08",
        ),
        entry_spot=SPOT + 300.0,
    )
    # the engine still holds Wednesday's memory when Thursday's stop arrives
    orch.rules_engine._roll_day(NOW - timedelta(days=1))  # type: ignore[union-attr]
    t = NOW.replace(hour=11, minute=0, second=0)
    alerts = await orch.check_advisory_alerts(t)
    assert [a.title.split(":")[0] for a in alerts] == ["EXIT ALERT"]
    key = ("NIFTY", "SWING_CREDIT", "BULLISH")
    assert key in orch.rules_engine.memory.stopped  # type: ignore[union-attr]
    # a restart later that day rebuilds it from the exit date, not the entry date
    orch.rules_engine._day = None  # type: ignore[union-attr]
    orch._rehydrate_rules_memory(t)
    assert key in orch.rules_engine.memory.stopped  # type: ignore[union-attr]


def _rules_orch(tmp_path: Path, sent: list[str], **risk) -> TradingEngineOrchestrator:
    cfg = AppConfig()
    cfg.upstox.paper_cash_inr = 400_000
    cfg.upstox.paper_collateral_inr = 0
    cfg.runtime.rules_symbols = ["NIFTY"]
    cfg.telegram.enabled = True
    cfg.storage.sqlite_path = str(tmp_path / "state.db")
    cfg.storage.events_path = str(tmp_path / "none.yaml")
    cfg.risk.max_risk_per_trade_pct = 7.0
    cfg.risk.max_daily_drawdown_pct = 10.5
    cfg.risk.min_credit_risk_reward = 0.10
    cfg.risk.max_charges_to_reward_pct = 20.0
    cfg.risk.max_correlated_positions = 10
    cfg.risk.max_swing_positions = 10
    for k, v in risk.items():
        setattr(cfg.risk, k, v)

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


@pytest.mark.asyncio
async def test_positional_entry_alert_suppressed_past_wall_clock_cutoff(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent)
    orch.config.runtime.positional_entry_send_cutoff_ist = "15:22"
    # a late cycle: decided as of its slot (NOW), but the real clock is 15:25
    orch.wall_clock = lambda: NOW.replace(hour=15, minute=25)
    res = await orch.run_decision_cycle(now_ist=NOW)
    assert res.advisories == [] and sent == []
    assert any("suppressed (past 15:22 cutoff)" in n for n in res.notes), res.notes
    assert orch.advisory_tracker.get_open_tracked() == []  # not tracked, not marked fired
    # in time: the same setup is sent
    orch.wall_clock = lambda: NOW
    res = await orch.run_decision_cycle(now_ist=NOW)
    assert "SWING_CREDIT" in {a.strategy for a in res.advisories}
    assert len(sent) == len(res.advisories)


@pytest.mark.asyncio
async def test_swing_window_from_1515_rejects_an_earlier_positional_entry(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent, swing_entry_start_ist="15:15")
    res = await orch.run_decision_cycle(now_ist=NOW)  # 14:45
    assert res.advisories == [] and sent == []
    assert any("outside swing entry window 15:15-15:20" in n for n in res.notes), res.notes


@pytest.mark.asyncio
async def test_uncertain_entry_is_reserved_before_send_and_not_replayed(tmp_path, monkeypatch):
    sent = []
    orch = _rules_orch(tmp_path, sent)

    async def timeout_after_accept(advisory):
        # Model Telegram accepting a message but the response being lost.
        sent.append(advisory.advisory_id)
        raise httpx.ReadTimeout("response lost")

    monkeypatch.setattr(orch.notifier, "send_strategy_advisory", timeout_after_accept)
    result = await orch.run_decision_cycle(NOW)
    assert not result.advisories and len(sent) == 1
    (reserved,) = orch.advisory_tracker.get_open_tracked()
    assert reserved.advisory_id == sent[0] and reserved.status == "ENTRY_UNCONFIRMED"
    restarted = _rules_orch(tmp_path, sent)
    result = await restarted.run_decision_cycle(NOW)
    assert not result.advisories and len(sent) == 1
    restarted.wall_clock = lambda: NOW
    # Only after checking broker and confirming no fill can the reservation be released.
    assert "Confirmed" in restarted.confirm_advisory_close(f"{reserved.advisory_id} 0")
    assert restarted.advisory_tracker.get_open_tracked() == []
    await orch.notifier.close()
    await restarted.notifier.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["wide", "oi", "volume"])
async def test_selected_leg_liquidity_is_not_bypassed(tmp_path, bad, monkeypatch):
    sent = []
    orch = _rules_orch(tmp_path, sent)
    get_chain = orch.provider.get_option_chain

    async def illiquid(*args, **kwargs):
        snap = await get_chain(*args, **kwargs)
        updates = {"oi": 0} if bad == "oi" else {"volume": 0}
        if bad == "wide":
            return snap.model_copy(
                update={
                    "contracts": [c.model_copy(update={"ask": c.bid * 2}) for c in snap.contracts]
                }
            )
        return snap.model_copy(
            update={"contracts": [c.model_copy(update=updates) for c in snap.contracts]}
        )

    monkeypatch.setattr(orch.provider, "get_option_chain", illiquid)
    result = await orch.run_decision_cycle(NOW)
    assert not result.advisories and not sent
    assert any("liquidity" in n for n in result.notes)
    await orch.notifier.close()


def test_close_confirmation_is_atomic_and_loss_drives_daily_limits(tmp_path):
    from test_live_alerting_fixes import _credit_advisory

    orch = _rules_orch(tmp_path, [])
    orch.wall_clock = lambda: NOW
    advisory = _credit_advisory(approved_lots=1, max_loss_cap_inr=10_400, target_price=24_100)
    ident = orch.advisory_tracker.record_advisory(advisory, 24_000)
    # Spot up, option spread down: a spot target is not a monetary WIN.
    orch.advisory_tracker.evaluate_live_alerts(
        {"NIFTY": 24_100},
        NOW,
        leg_quotes={
            "NIFTY_23300_PE": QuoteTick(symbol="long", bid=20, ask=21, ltp=20),
            "NIFTY_23500_PE": QuoteTick(symbol="short", bid=100, ask=101, ltp=100),
        },
    )
    for invalid in (f"{ident} nan", f"{ident} inf", "bad", f"{ident} -1 extra"):
        assert "Usage:" in orch.confirm_advisory_close(invalid)
    with sqlite3.connect(orch.risk_store.db_path) as conn:
        conn.execute("""CREATE TRIGGER fail_close BEFORE UPDATE OF confirmed_pnl_inr
                     ON tracked_advisories BEGIN SELECT RAISE(ABORT, 'disk failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="disk failure"):
        orch.confirm_advisory_close(f"{ident} -45000")
    assert orch.risk_store.load_daily_state(NOW.date()).realized_pnl_inr == 0
    assert orch.advisory_tracker.get_advisory(ident).status != "CLOSED"
    with sqlite3.connect(orch.risk_store.db_path) as conn:
        conn.execute("DROP TRIGGER fail_close")
    assert "Confirmed" in orch.confirm_advisory_close(f"{ident} -45000")
    state = orch.risk_store.load_daily_state(NOW.date())
    assert state.realized_pnl_inr == -45000 and state.kill_switch_active
    assert state.consecutive_losses == 1 and state.symbol_attempts == {"NIFTY": 1}
    assert orch.advisory_tracker.get_advisory(ident).outcome == "LOSS"
    # Restart and next-day repeated acknowledgments cannot double-count the same money.
    restarted = _rules_orch(tmp_path, [])
    restarted.wall_clock = lambda: NOW + timedelta(days=1)
    assert "already closed" in restarted.confirm_advisory_close(f"{ident} -45000")
    assert (
        restarted.risk_store.load_daily_state((NOW + timedelta(days=1)).date()).realized_pnl_inr
        == 0
    )
    assert restarted._get_account_snapshot(NOW).cash_balance_inr == 355_000


@pytest.mark.asyncio
async def test_unmarked_or_losing_open_book_cannot_evade_loss_guard(tmp_path):
    from test_trade_review_fixes import MIDCP_LEGS, _midcp_advisory

    sent = []
    orch = _rules_orch(tmp_path, sent)
    orch.advisory_tracker.record_advisory(_midcp_advisory(approved_lots=10), 14514.8)
    result = await orch.run_decision_cycle(NOW)
    assert not sent and "missing executable" in result.notes[0]
    orch.provider.quotes = {
        MIDCP_LEGS[0]["symbol"]: QuoteTick(symbol="long", bid=300, ask=301, ltp=300),
        MIDCP_LEGS[1]["symbol"]: QuoteTick(symbol="short", bid=250, ask=251, ltp=250),
    }
    result = await orch.run_decision_cycle(NOW)
    # Debit 98.70 -> close value 49: -49.70 * 120 * 10 = -59,640, not zero or spot R.
    state = orch.risk_store.load_daily_state(NOW.date())
    assert state.advisory_unrealized_pnl_inr == -59_640 and state.realized_pnl_inr == 0
    assert not sent and not result.advisories
    assert any("Daily drawdown" in n for n in result.notes)
    assert orch._get_account_snapshot(NOW).cash_balance_inr == 340_360
    await orch.notifier.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("oi", "volume", "accepted"),
    [
        (100 * 65, 10 * 65, True),  # at the per-leg floor; far below the 50k ATM floor
        (100 * 65 - 65, 10 * 65, False),  # 99 lots of OI
        (100 * 65, 10 * 65 - 65, False),  # 9 lots traded
    ],
)
async def test_selected_leg_floors_are_in_lots(tmp_path, monkeypatch, oi, volume, accepted):
    sent = []
    orch = _rules_orch(tmp_path, sent)
    get_chain = orch.provider.get_option_chain

    async def thin(*args, **kwargs):
        snap = await get_chain(*args, **kwargs)
        upd = {"oi": oi, "volume": volume}
        return snap.model_copy(
            update={"contracts": [c.model_copy(update=upd) for c in snap.contracts]}
        )

    monkeypatch.setattr(orch.provider, "get_option_chain", thin)
    result = await orch.run_decision_cycle(NOW)
    assert bool(result.advisories) is accepted
    assert any("liquidity" in n for n in result.notes) is not accepted
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_naked_strangle_with_unmarkable_legs_warns_once(tmp_path: Path) -> None:
    """FAR_STRANGLE has no spot stop: when its legs can't be marked for ~5 minutes the
    trader is told once that the premium stop is not being checked."""
    from ai_automator.runtime.orchestrator import BLIND_PREMIUM_CHECKS
    from tests.test_live_alerting_fixes import _credit_advisory

    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent)
    legs = [
        {"symbol": f"NIFTY {k} {t}", "side": "SELL", "option_type": t, "strike": float(k),
         "bid": 10.0, "ask": 10.5, "lot_size": 65}
        for k, t in ((22800, "PE"), (25200, "CE"))
    ]  # fmt: skip
    orch.advisory_tracker.record_advisory(
        _credit_advisory(
            regime="FAR_STRANGLE",
            strategy="FAR_STRANGLE",
            action="SHORT_STRANGLE",
            direction="NEUTRAL",
            invalidation_low=None,
            legs=legs,
            entry_credit=20.0,
            premium_target_pct=None,
            premium_stop_mult=2.0,
            exit_days_before_expiry=0,
            max_hold_days=10,
        ),
        24_000,
    )

    async def down(symbols):
        raise RuntimeError("quotes endpoint 503")

    orch.provider.get_quotes = down
    for k in range(BLIND_PREMIUM_CHECKS + 5):
        await orch.check_advisory_alerts(NOW + timedelta(seconds=30 * k))
    blind = [t for t in sent if "MONITORING BLIND" in t]
    assert len(blind) == 1 and "FAR" in blind[0]
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_pause_survives_a_restart(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent)
    orch.paused_entries = True
    await orch.notifier.close()
    restarted = _rules_orch(tmp_path, sent)  # same state.db
    assert restarted.paused_entries is True
    res = await restarted.run_decision_cycle(NOW)
    assert res.advisories == [] and "paused" in res.notes[0]
    restarted.paused_entries = False
    assert _rules_orch(tmp_path, sent).paused_entries is False
    await restarted.notifier.close()
