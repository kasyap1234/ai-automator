"""Tests for pre-entry stop/target hygiene and the deterministic policy backtester."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ai_automator.execution_models import PositionDirection, TradeAction, TradePlan
from ai_automator.risk.levels import enforce_plan_levels


def _plan(direction: PositionDirection, low=None, high=None, target=None) -> TradePlan:
    return TradePlan(
        plan_id="T",
        underlying="NIFTY",
        action=TradeAction.DEBIT_SPREAD,
        direction=direction,
        invalidation_price_low=low,
        invalidation_price_high=high,
        target_underlying_price=target,
        estimated_margin_per_lot_inr=45_000.0,
    )


def test_bullish_stop_pushed_to_atr_floor_and_target_extended_to_2r() -> None:
    plan, notes = enforce_plan_levels(
        _plan(PositionDirection.BULLISH, low=24_190.0, target=24_230.0),
        spot=24_200.0,
        atr_15m=30.0,
    )
    assert plan.invalidation_price_low == pytest.approx(24_170.0)
    assert plan.target_underlying_price == pytest.approx(24_260.0)
    assert len(notes) == 2


def test_bearish_wide_levels_left_untouched() -> None:
    original = _plan(PositionDirection.BEARISH, high=24_260.0, target=24_000.0)
    plan, notes = enforce_plan_levels(original, spot=24_200.0, atr_15m=30.0)
    assert notes == []
    assert plan.invalidation_price_high == 24_260.0
    assert plan.target_underlying_price == 24_000.0


def test_bearish_missing_target_is_set_at_2r() -> None:
    plan, _ = enforce_plan_levels(
        _plan(PositionDirection.BEARISH, high=24_250.0), spot=24_200.0, atr_15m=30.0
    )
    assert plan.target_underlying_price == pytest.approx(24_100.0)


def test_neutral_and_disabled_pass_through() -> None:
    neutral = _plan(PositionDirection.NEUTRAL, low=24_100.0, high=24_300.0)
    assert enforce_plan_levels(neutral, spot=24_200.0, atr_15m=30.0) == (neutral, [])
    tight = _plan(PositionDirection.BULLISH, low=24_195.0, target=24_205.0)
    plan, notes = enforce_plan_levels(
        tight, spot=24_200.0, atr_15m=30.0, min_stop_atr_mult=0.0, min_target_r=0.0
    )
    assert notes == [] and plan is tight


RECORDING = Path("data/recordings/upstox_nov26_27")


@pytest.mark.skipif(not RECORDING.exists(), reason="recorded session not available")
def test_backtester_runs_on_recorded_session_with_costs() -> None:
    from ai_automator.backtest.sim import PolicyConfig, RecordedMarket, run_backtest
    from ai_automator.config import load_config

    cfg = load_config("config/settings.yaml")
    mkt = RecordedMarket(RECORDING)
    assert mkt.trading_days and all(isinstance(d, date) for d in mkt.trading_days)
    res = run_backtest(mkt, cfg, PolicyConfig(name="t", risk=cfg.risk))
    s = res.summary()
    assert s["days"] == len(mkt.trading_days)
    for t in res.trades:
        assert t.charges_inr > 0
        assert t.exit_reason in {"STOP", "TRAIL_STOP", "TARGET", "EOD"}
