"""Tests for YAML configuration loading and validation guards."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_automator.config import (
    AppConfig,
    CollateralConfig,
    RiskConfig,
    RuntimeConfig,
    ShadowBookConfig,
    load_config,
)


def test_load_default_settings_yaml() -> None:
    cfg = load_config("config/settings.yaml")
    assert cfg.upstox.base_url == "https://api.upstox.com"
    assert cfg.runtime.rules_symbols == ["NIFTY", "BANKNIFTY"]
    assert cfg.collateral.liquidbees_pct == pytest.approx(0.70)
    assert cfg.collateral.niftybees_pct == pytest.approx(0.30)
    assert cfg.risk.max_risk_per_trade_pct == 7.0
    assert cfg.risk.max_daily_drawdown_pct == 10.5


def test_collateral_weights_must_sum_to_one() -> None:
    with pytest.raises(ValidationError, match="Collateral weights"):
        CollateralConfig(liquidbees_pct=0.60, niftybees_pct=0.25)


def test_invalid_time_windows_rejected() -> None:
    with pytest.raises(ValidationError, match="entry_end_ist"):
        RiskConfig(entry_start_ist="09:30", entry_end_ist="15:15", auto_squareoff_ist="15:10")

    with pytest.raises(ValidationError, match="entry_start_ist"):
        RiskConfig(entry_start_ist="14:45", entry_end_ist="14:30", auto_squareoff_ist="15:10")


def test_default_app_config_valid() -> None:
    cfg = AppConfig()
    assert cfg.runtime.rules_strategies is None


def test_removed_strategies_are_rejected_by_config():
    for name in ("TREND_ORB", "CALENDAR", "SWING_CREDIT_L2"):
        with pytest.raises(ValidationError):
            RuntimeConfig(rules_strategies=[name])
        with pytest.raises(ValidationError):
            ShadowBookConfig(name="X", strategies=[name])
