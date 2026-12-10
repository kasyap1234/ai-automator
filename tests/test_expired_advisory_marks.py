"""An advisory whose contracts expired must not block entries forever (2026-12-09).

Advisory #3's legs expired on 2026-12-08 while it waited for /closed. With no quotes for
expired contracts, every decision cycle from 12-09 blocked entries, and only the log said so.
Expired structures are now marked at their cash settlement (the index close on expiry day),
and a blocked day sends one Telegram notice that names the cause.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest
from test_live_alerting_fixes import _credit_advisory
from test_live_rules_cycle_e2e import _rules_orch

from ai_automator.data.provider import IST
from ai_automator.execution_models import QuoteTick
from ai_automator.runtime.advisory_tracker import settlement_pnl

LEGS = [  # a 23500/23300 bull put spread sold for a credit of 40 (expiry 2026-12-08)
    {
        "symbol": "NIFTY_23300_PE",
        "side": "BUY",
        "option_type": "PE",
        "strike": 23_300.0,
        "bid": 19.5,
        "ask": 20.0,
        "lot_size": 65,
    },
    {
        "symbol": "NIFTY_23500_PE",
        "side": "SELL",
        "option_type": "PE",
        "strike": 23_500.0,
        "bid": 60.0,
        "ask": 60.5,
        "lot_size": 65,
    },
]
DAY_AFTER = datetime(2026, 12, 9, 10, 0, 20, tzinfo=IST)


def test_settlement_pnl_is_intrinsic_at_the_expiry_close() -> None:
    # both legs expire worthless: the whole credit is kept (2 lots x 65 x 40)
    pnl, entry, val = settlement_pnl(LEGS, 2, 25_900.0)
    assert (pnl, entry, val) == (5_200.0, 40.0, 0.0)
    # close between the strikes: the short put is worth 100, the long wing nothing
    pnl, _, val = settlement_pnl(LEGS, 2, 23_400.0)
    assert val == -100.0 and pnl == (40.0 - 100.0) * 130
    # below both strikes: the loss is capped at the width
    pnl, _, val = settlement_pnl(LEGS, 2, 23_000.0)
    assert val == -200.0 and pnl == (40.0 - 200.0) * 130
    assert settlement_pnl(LEGS, 2, None) is None
    assert settlement_pnl(LEGS, 2, float("nan")) is None
    assert settlement_pnl([], 2, 25_000.0) is None


def _expired_exit_requested(orch) -> int:
    ident = orch.advisory_tracker.record_advisory(_credit_advisory(legs=LEGS), 24_000)
    quotes = {
        "NIFTY_23300_PE": QuoteTick(symbol="long", bid=1, ask=1.5, ltp=1),
        "NIFTY_23500_PE": QuoteTick(symbol="short", bid=10, ask=11, ltp=10),
    }
    orch.advisory_tracker.evaluate_live_alerts({}, DAY_AFTER, leg_quotes=quotes)
    assert orch.advisory_tracker.get_advisory(ident).status == "EXIT_REQUESTED"
    orch.provider.quotes = {}  # the contracts expired: Upstox has no quotes for them
    return ident


def _daily_closes(orch, closes: dict[str, float]) -> None:
    real = orch.provider.get_candles

    async def get_candles(symbol, timeframe, limit=200, as_of=None):
        if timeframe == "1d":
            idx = pd.DatetimeIndex([pd.Timestamp(d, tz=IST) for d in closes])
            return pd.DataFrame({"close": list(closes.values())}, index=idx)
        return await real(symbol, timeframe, limit=limit, as_of=as_of)

    orch.provider.get_candles = get_candles


@pytest.mark.asyncio
async def test_expired_advisory_is_marked_at_settlement_and_does_not_block(tmp_path):
    orch = _rules_orch(tmp_path, [])
    ident = _expired_exit_requested(orch)
    _daily_closes(orch, {"2026-12-07": 25_700.0, "2026-12-08": 25_900.0})
    assert await orch._refresh_advisory_marks(DAY_AFTER) is True
    assert orch._entry_block_reasons == []
    state = orch.risk_store.load_daily_state(DAY_AFTER.date())
    assert state.advisory_unrealized_pnl_inr == 0.0  # expired worthless: no open loss
    # its margin stays reserved until the operator confirms with /closed
    assert [p.plan_id for p in orch._tracked_as_positions(DAY_AFTER)] == [f"ADV-{ident}"]
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_expired_loss_counts_as_open_loss(tmp_path):
    orch = _rules_orch(tmp_path, [])
    _expired_exit_requested(orch)
    _daily_closes(orch, {"2026-12-08": 23_400.0})
    assert await orch._refresh_advisory_marks(DAY_AFTER) is True
    state = orch.risk_store.load_daily_state(DAY_AFTER.date())
    assert state.advisory_unrealized_pnl_inr == (40.0 - 100.0) * 130
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_missing_settlement_close_blocks_and_tells_the_trader_once(tmp_path):
    sent: list[str] = []
    orch = _rules_orch(tmp_path, sent)
    ident = _expired_exit_requested(orch)
    _daily_closes(orch, {"2026-12-07": 25_700.0})  # no bar for the expiry day
    sent.clear()

    first = await orch.run_decision_cycle(DAY_AFTER)
    assert any(f"#{ident} NIFTY: expired 2026-12-08" in n for n in first.notes)
    assert not [t for t in sent if "ENTRIES BLOCKED" in t]  # one blocked cycle is noise

    await orch.run_decision_cycle(DAY_AFTER.replace(minute=15))
    notices = [t for t in sent if "ENTRIES BLOCKED" in t]
    assert len(notices) == 1
    assert f"#{ident} NIFTY" in notices[0] and "/closed 3 1300" in notices[0]

    await orch.run_decision_cycle(DAY_AFTER.replace(minute=30))
    assert len([t for t in sent if "ENTRIES BLOCKED" in t]) == 1  # once a day
    await orch.notifier.close()


@pytest.mark.asyncio
async def test_live_contract_without_quotes_still_blocks(tmp_path):
    orch = _rules_orch(tmp_path, [])
    ident = orch.advisory_tracker.record_advisory(_credit_advisory(legs=LEGS), 24_000)
    orch.provider.quotes = {}
    before_expiry = datetime(2026, 12, 4, 10, 0, 20, tzinfo=IST)
    assert await orch._refresh_advisory_marks(before_expiry) is False
    assert orch._entry_block_reasons == [f"#{ident} NIFTY: no usable quotes for its legs"]
    await orch.notifier.close()
