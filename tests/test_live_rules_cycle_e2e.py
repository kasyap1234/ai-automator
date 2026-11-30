"""End-to-end live rules path: provider -> playbook -> RiskGate -> Telegram -> tracker -> exits."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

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
                        bid=round(max(0.05, px - 0.5), 2),
                        ask=round(px + 0.5, 2),
                        oi=100_000,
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
    cfg.runtime.decision_engine = "rules"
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
        scanner=SimpleNamespace(),  # type: ignore[arg-type]
        graph=SimpleNamespace(),  # type: ignore[arg-type]
        risk_gate=RiskGate(cfg.risk, cfg.collateral, cfg.execution),
        risk_store=RiskStateStore(cfg.storage.sqlite_path),
        notifier=TelegramNotifier(cfg.telegram, bot_token="t", chat_id="1", client=client),
    )

    res = await orch.run_decision_cycle(now_ist=NOW, render_charts=False)
    strategies = {a.strategy for a in res.advisories}
    assert "SWING_CREDIT" in strategies, res.notes
    assert len(sent) == len(res.advisories)
    tracked = {a.strategy: a for a in orch.advisory_tracker.get_open_tracked()}
    swing = tracked["SWING_CREDIT"]
    assert swing.tracks_premium and swing.product == "NRML" and swing.expiry == EXPIRIES[0]
    assert swing.estimated_margin_inr > 0

    # a second cycle must not re-send the same books (duplicate lock + one-shot memory)
    again = await orch.run_decision_cycle(now_ist=NOW + timedelta(minutes=15), render_charts=False)
    assert again.advisories == []

    # ...and a restarted daemon (fresh engine memory) does not either
    orch.rules_engine._day = None  # type: ignore[union-attr]
    again = await orch.run_decision_cycle(now_ist=NOW + timedelta(minutes=30), render_charts=False)
    assert again.advisories == []

    # next morning: option prices decayed. Before the intraday feed has a closed bar for
    # today, nothing is judged on yesterday's close.
    for leg in swing.legs:
        provider.quotes[leg["symbol"]] = QuoteTick(
            symbol=leg["symbol"], bid=0.05, ask=0.05, ltp=0.05
        )
    nxt = datetime(2026, 11, 27, 10, 0, 10, tzinfo=IST)
    assert await orch.check_advisory_alerts(nxt) == []

    friday = _intraday([nxt.date()], 5, nxt)
    provider.frames["5m"] = pd.concat([provider.frames["5m"], friday])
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
    assert len(sent) == n_before and orch._unsent_alerts
    fail["on"] = False
    await orch.check_advisory_alerts(nxt + timedelta(seconds=30))
    assert len(sent) == n_before + len(alerts) and not orch._unsent_alerts
    # the close was fed to the daily risk state (attempts/day, consecutive losses)
    state = orch.risk_store.load_daily_state(nxt.date())
    assert state.symbol_attempts.get("NIFTY", 0) == len(alerts)
    await orch.notifier._client.aclose()
    await client.aclose()


@pytest.mark.asyncio
async def test_stop_on_a_later_day_survives_day_roll_for_checklist_c4(tmp_path: Path) -> None:
    from ai_automator.interfaces.telegram import StrategyAdvisory

    cfg = AppConfig()
    cfg.runtime.decision_engine = "rules"
    cfg.storage.sqlite_path = str(tmp_path / "s.db")
    cfg.storage.events_path = str(tmp_path / "none.yaml")
    provider = FakeUpstox()
    orch = TradingEngineOrchestrator(
        config=cfg,
        provider=provider,
        scanner=SimpleNamespace(),  # type: ignore[arg-type]
        graph=SimpleNamespace(),  # type: ignore[arg-type]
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
    cfg.runtime.decision_engine = "rules"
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
        scanner=SimpleNamespace(),  # type: ignore[arg-type]
        graph=SimpleNamespace(),  # type: ignore[arg-type]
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
    res = await orch.run_decision_cycle(now_ist=NOW, render_charts=False)
    assert res.advisories == [] and sent == []
    assert any("suppressed (past 15:22 cutoff)" in n for n in res.notes), res.notes
    assert orch.advisory_tracker.get_open_tracked() == []  # not tracked, not marked fired
    # in time: the same setup is sent
    orch.wall_clock = lambda: NOW
    res = await orch.run_decision_cycle(now_ist=NOW, render_charts=False)
    assert "SWING_CREDIT" in {a.strategy for a in res.advisories}
    assert len(sent) == len(res.advisories)


@pytest.mark.asyncio
async def test_swing_window_from_1515_rejects_an_earlier_positional_entry(tmp_path: Path) -> None:
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent, swing_entry_start_ist="15:15")
    res = await orch.run_decision_cycle(now_ist=NOW, render_charts=False)  # 14:45
    assert res.advisories == [] and sent == []
    assert any("outside swing entry window 15:15-15:20" in n for n in res.notes), res.notes
