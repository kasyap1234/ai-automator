"""Live-path fixes from the 2026-12-02 five-reviewer audit."""

from __future__ import annotations

from datetime import date, timedelta

import httpx
import pandas as pd
import pytest
from test_live_alerting_fixes import _credit_advisory
from test_live_rules_cycle_e2e import NOW, _rules_orch
from test_rules_playbook import _chain

from ai_automator.data.provider import IST
from ai_automator.data.recorder import SessionRecorder
from ai_automator.execution_models import QuoteTick
from ai_automator.models import OptionChainSnapshot, OptionContract, OptionType
from ai_automator.runtime.live_runner import LiveSessionRecorderLoop
from ai_automator.strategies.features import build_context

# --- 1. an entry whose Telegram send failed is still exit-monitored -------------------


@pytest.mark.asyncio
async def test_unconfirmed_entry_becomes_tracked_with_a_durable_notice(tmp_path, monkeypatch):
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent)

    async def timeout_after_accept(advisory):
        raise httpx.ReadTimeout("response lost")  # Telegram may have shown it anyway

    monkeypatch.setattr(orch.notifier, "send_strategy_advisory", timeout_after_accept)
    await orch.run_decision_cycle(NOW, render_charts=False)
    (adv,) = orch.advisory_tracker.get_open_tracked()
    assert adv.status == "ENTRY_UNCONFIRMED"
    assert await orch._refresh_advisory_marks(NOW) is False  # blocks entries meanwhile

    # within a minute nothing changes (the normal send path is still in flight)
    await orch.check_advisory_alerts(NOW + timedelta(seconds=30))
    assert orch.advisory_tracker.get_advisory(adv.advisory_id).status == "ENTRY_UNCONFIRMED"

    await orch.check_advisory_alerts(NOW + timedelta(minutes=2))
    assert orch.advisory_tracker.get_advisory(adv.advisory_id).status == "OPEN"
    notice = [t for t in sent if "ENTRY DELIVERY UNCERTAIN" in t]
    assert len(notice) == 1 and f"/closed {adv.advisory_id} 0" in notice[0]
    assert orch.advisory_tracker.pending_alerts() == []  # delivered, not resent
    await orch.check_advisory_alerts(NOW + timedelta(minutes=3))
    assert len([t for t in sent if "ENTRY DELIVERY UNCERTAIN" in t]) == 1
    await orch.notifier.close()


def test_unconfirmed_entry_left_by_a_crash_is_exit_monitored(tmp_path):
    from test_live_alerting_fixes import AdvisoryTracker

    tracker = AdvisoryTracker(tmp_path / "t.db")
    ident = tracker.record_advisory(_credit_advisory(), 24_000, pending_delivery=True)
    t = _credit_advisory().timestamp + timedelta(minutes=5)
    (notice,) = tracker.resolve_unconfirmed_entries(t)
    assert notice.advisory_id == ident and notice.urgent
    # spot through the short strike: the stop alert now fires
    (alert,) = tracker.evaluate_live_alerts({"NIFTY": 23_400.0}, t)
    assert alert.title.startswith("EXIT ALERT") and alert.advisory_id == ident


# --- 4. an exit request no longer blocks the next entry cycle ------------------------


@pytest.mark.asyncio
async def test_exit_requested_position_does_not_block_entries(tmp_path):
    orch = _rules_orch(tmp_path, [])
    legs = [  # entry quotes as a real alert carries them (credit 40)
        {"symbol": "NIFTY_23300_PE", "side": "BUY", "option_type": "PE", "strike": 23_300.0,
         "bid": 19.5, "ask": 20.0, "lot_size": 65},
        {"symbol": "NIFTY_23500_PE", "side": "SELL", "option_type": "PE", "strike": 23_500.0,
         "bid": 60.0, "ask": 60.5, "lot_size": 65},
    ]
    ident = orch.advisory_tracker.record_advisory(_credit_advisory(legs=legs), 24_000)
    quotes = {
        "NIFTY_23300_PE": QuoteTick(symbol="long", bid=1, ask=1.5, ltp=1),
        "NIFTY_23500_PE": QuoteTick(symbol="short", bid=10, ask=11, ltp=10),
    }
    (alert,) = orch.advisory_tracker.evaluate_live_alerts({}, NOW, leg_quotes=quotes)
    assert orch.advisory_tracker.get_advisory(ident).status == "EXIT_REQUESTED"
    orch.provider.quotes = quotes
    assert await orch._refresh_advisory_marks(NOW) is True
    # its margin stays reserved until /closed
    assert [p.plan_id for p in orch._tracked_as_positions(NOW)] == [f"ADV-{ident}"]
    await orch.notifier.close()


# --- 2. no intraday bars: stops fall back to the index LTP, else a loud warning --------


def _no_intraday_today(orch):
    real = orch.provider.get_candles

    async def get_candles(symbol, timeframe, limit=200, as_of=None):
        df = await real(symbol, timeframe, limit=limit, as_of=as_of)
        if str(timeframe) == "5m":
            return df[df.index.date < NOW.date()]
        return df

    orch.provider.get_candles = get_candles


@pytest.mark.asyncio
async def test_missing_intraday_bars_judge_stops_on_index_ltp(tmp_path):
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent)
    _no_intraday_today(orch)
    ident = orch.advisory_tracker.record_advisory(_credit_advisory(), 24_000)

    async def tick(symbol):
        return QuoteTick(symbol=symbol, bid=0, ask=0, ltp=23_400.0)  # below the 23,500 stop

    orch.provider.get_quote_tick = tick
    alerts = await orch.check_advisory_alerts(NOW)
    assert [a.advisory_id for a in alerts] == [ident]
    assert alerts[0].title.startswith("EXIT ALERT")
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_no_spot_at_all_warns_once_per_day(tmp_path):
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent)
    _no_intraday_today(orch)
    orch.advisory_tracker.record_advisory(_credit_advisory(), 24_000)

    async def tick(symbol):
        raise RuntimeError("quote endpoint down")

    orch.provider.get_quote_tick = tick
    assert await orch.check_advisory_alerts(NOW) == []
    await orch.check_advisory_alerts(NOW + timedelta(minutes=1))
    blind = [t for t in sent if "EXIT MONITORING BLIND" in t]
    assert len(blind) == 1 and "NIFTY" in blind[0]
    # outside the session nobody is warned
    sent.clear()
    orch._blind_spot_warned.clear()
    await orch.check_advisory_alerts(NOW.replace(hour=16))
    assert sent == []
    await orch.notifier.close()


# --- 6. a feed IV of 0.0 means "no IV", not zero volatility ----------------------------


def test_zero_iv_from_the_feed_is_ignored() -> None:
    idx15 = pd.date_range("2026-11-25 09:15", periods=60, freq="15min", tz=IST)
    bars = dict(open=24_200.0, high=24_210.0, low=24_190.0, close=24_200.0)
    c15 = pd.DataFrame(bars, index=idx15)
    now = idx15[-1].to_pydatetime() + timedelta(minutes=15)
    c5 = c15[c15.index.date == now.date()]
    front = _chain()
    front.loc[front["option_type"] == "PE", "iv"] = 0.0  # Upstox: PE side unquoted
    far = _chain(expiry="2026-12-29").assign(iv=0.0)  # no IV anywhere on this expiry
    ctx = build_context("NIFTY", now, c5, c15, c15.iloc[:0], c15.iloc[:0], pd.concat([front, far]))
    assert ctx is not None
    assert ctx.atm_iv == pytest.approx(15.0)  # was 7.5: CE 15 averaged with PE 0
    assert ctx.iv_for(date(2026, 11, 30)) == pytest.approx(15.0)
    assert ctx.iv_for(date(2026, 12, 29)) is None


# --- 3. the recorder appends part files instead of rewriting the day ------------------


def _snap(ts, n=3) -> OptionChainSnapshot:
    contracts = [
        OptionContract(
            symbol=f"NIFTY {24_000 + 50 * i} PE 08 DEC 26",
            underlying="NIFTY",
            expiry=date(2026, 12, 8),
            strike=24_000.0 + 50 * i,
            option_type=OptionType.PE,
            ltp=10.0 + i,
            bid=9.5 + i,
            ask=10.5 + i,
            oi=1000,
            volume=100,
            lot_size=65,
        )
        for i in range(n)
    ]
    return OptionChainSnapshot(
        underlying="NIFTY", spot_price=24_100.0, timestamp=ts, expiry=date(2026, 12, 8),
        contracts=contracts,
    )


def test_recorder_chain_parts_are_merged_after_the_session(tmp_path):
    day = tmp_path / "live" / "2026-12-02"
    rec = SessionRecorder(day, chain_parts=True)
    t0 = NOW.replace(hour=9, minute=15)
    for k in range(3):
        rec.record_option_chain(_snap(t0 + timedelta(minutes=5 * k)))
        rec.flush()
    assert not rec.option_chains_path.exists()  # nothing re-read or rewritten in-session
    assert len(list(rec.chain_parts_dir.glob("part-*.parquet"))) == 3

    # a restart mid-day keeps numbering past the existing parts
    rec2 = SessionRecorder(day, chain_parts=True)
    rec2.record_option_chain(_snap(t0 + timedelta(minutes=15)))
    rec2.flush()
    assert len(list(rec.chain_parts_dir.glob("part-*.parquet"))) == 4

    loop = LiveSessionRecorderLoop(provider=None, recordings_root=tmp_path / "live")  # type: ignore[arg-type]
    assert loop.consolidate_recordings() == 1
    merged = pd.read_parquet(rec.option_chains_path)
    assert len(merged) == 4 * 3 and merged["timestamp"].nunique() == 4
    assert not rec.chain_parts_dir.exists()
    assert loop.consolidate_recordings() == 0  # idempotent

    # later parts merge into the existing day file, de-duplicated
    rec3 = SessionRecorder(day, chain_parts=True)
    rec3.record_option_chain(_snap(t0 + timedelta(minutes=15)))  # same snapshot again
    rec3.record_option_chain(_snap(t0 + timedelta(minutes=20)))
    rec3.flush()
    assert rec3.consolidate_chain_parts() == 5 * 3
