"""Typed configuration models and YAML loader."""

from __future__ import annotations

from datetime import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


def _parse_hhmm(value: str) -> time:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time format: {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    return time(hour=hour, minute=minute)


class UpstoxConfig(BaseModel):
    base_url: str = "https://api.upstox.com"
    access_token_env: str = "UPSTOX_ACCESS_TOKEN"
    instruments_url: str = (
        "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
    )
    instruments_cache_path: str = "data/upstox_nse_instruments.json.gz"
    timeout_seconds: float = Field(default=20.0, gt=0)
    max_universe_symbols: int = Field(default=0, ge=0)
    paper_cash_inr: float = Field(default=500_000.0, gt=0)
    paper_collateral_inr: float = Field(default=500_000.0, ge=0)


class CollateralConfig(BaseModel):
    liquidbees_pct: float = Field(default=0.70, ge=0.0, le=1.0)
    niftybees_pct: float = Field(default=0.30, ge=0.0, le=1.0)
    haircut_pct: float = Field(default=0.10, ge=0.0, lt=1.0)
    # Annual % earned by capital parked in a liquid fund / liquid ETF pledged as margin
    # (counts as cash-equivalent collateral). Backtest reporting only: added to the
    # whole-book summary as interest, never to per-strategy P&L. 0 = ignore.
    idle_yield_pct: float = Field(default=0.0, ge=0.0, le=20.0)
    # Share of capital kept in plain cash for premium debits and daily MTM; earns nothing.
    cash_buffer_pct: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_weights(self) -> CollateralConfig:
        total = self.liquidbees_pct + self.niftybees_pct
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Collateral weights must sum to 1.0 (got {total:.4f})"
            )
        return self


class LiquidityConfig(BaseModel):
    max_bid_ask_spread_pct: float = Field(default=1.5, gt=0.0, le=20.0)
    min_atm_oi: int = Field(default=50_000, ge=0)
    min_atm_volume: int = Field(default=1_000, ge=0)
    # Every selected leg of a rules entry (incl. protective wings), in lots of that index so
    # one rule fits NIFTY (65) and MIDCPNIFTY (120). The ATM floors above are for the scanner;
    # applied to far monthly wings they rejected nearly every BANKNIFTY/FINNIFTY/MIDCPNIFTY
    # monthly leg. Round values (OI >= 20x a 5-lot order), not tuned on backtest returns.
    min_leg_oi_lots: int = Field(default=100, ge=0)
    min_leg_volume_lots: int = Field(default=10, ge=0)
    min_option_ltp: float = Field(default=5.0, gt=0.0)
    strike_window: int = Field(default=5, ge=1, le=20)
    min_abs_delta: float = Field(default=0.15, ge=0.0, le=1.0)
    max_abs_delta: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_delta_range(self) -> LiquidityConfig:
        if self.min_abs_delta >= self.max_abs_delta:
            raise ValueError("min_abs_delta must be strictly less than max_abs_delta")
        return self


class ExpiryConfig(BaseModel):
    auto_roll_0dte: bool = True
    stock_monthly_roll_dte: int = Field(default=2, ge=0, le=10)


class PillarWeights(BaseModel):
    structure: float = Field(default=0.45, ge=0.0, le=1.0)
    derivatives: float = Field(default=0.35, ge=0.0, le=1.0)
    relative_strength: float = Field(default=0.20, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> PillarWeights:
        total = self.structure + self.derivatives + self.relative_strength
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Pillar weights must sum to 1.0 (got {total:.4f})")
        return self


class ScannerConfig(BaseModel):
    top_n_candidates: int = Field(default=5, ge=1, le=25)
    timeframes: list[Literal["1d", "1h", "15m", "5m"]] = Field(
        default_factory=lambda: ["1d", "1h", "15m", "5m"]
    )
    pivot_left: int = Field(default=3, ge=1, le=10)
    pivot_right: int = Field(default=3, ge=1, le=10)
    atr_period: int = Field(default=14, ge=2, le=50)
    rvol_period: int = Field(default=20, ge=2, le=100)
    rvol_spike_threshold: float = Field(default=2.0, gt=1.0)
    pillar_weights: PillarWeights = Field(default_factory=PillarWeights)


class RiskConfig(BaseModel):
    max_risk_per_trade_pct: float = Field(default=2.0, gt=0.0, le=10.0)
    max_daily_drawdown_pct: float = Field(default=5.0, gt=0.0, le=25.0)
    max_concurrent_trades: int = Field(default=5, ge=1, le=20)
    max_correlated_positions: int = Field(default=2, ge=1, le=10)
    max_collateral_utilization_pct: float = Field(default=80.0, gt=0.0, le=95.0)
    min_risk_reward: float = Field(default=1.2, gt=0.0, le=10.0)
    min_credit_risk_reward: float = Field(default=0.35, gt=0.0, le=5.0)
    max_charges_to_reward_pct: float = Field(default=12.0, gt=0.0, le=100.0)
    max_trades_per_day: int = Field(default=0, ge=0, le=50)
    entry_start_ist: str = "09:30"
    entry_end_ist: str = "14:30"
    auto_squareoff_ist: str = "15:10"  # MIS (intraday) only; NRML positions carry overnight
    swing_entry_start_ist: str = "14:30"
    swing_entry_end_ist: str = "15:20"
    max_swing_positions: int = Field(default=2, ge=0, le=10)
    symbol_cooldown_minutes: int = Field(default=30, ge=0)
    max_attempts_per_symbol_per_day: int = Field(default=2, ge=1)
    consecutive_loss_trigger: int = Field(default=2, ge=1)
    consecutive_loss_pause_minutes: int = Field(default=45, ge=0)
    consecutive_loss_size_multiplier: float = Field(default=0.5, gt=0.0, le=1.0)
    # Pre-entry level hygiene (0 disables). Backtests on recorded NIFTY/BANKNIFTY chains showed
    # stops inside 1x ATR(15m) get wicked out and sub-2R targets cap winners too early.
    min_stop_atr_mult: float = Field(default=1.0, ge=0.0, le=5.0)
    min_target_r: float = Field(default=2.0, ge=0.0, le=10.0)
    # Small accounts: when a strategy's weighted budget cannot afford one lot, still approve
    # 1 lot if that lot's max loss is <= this % of capital (0 = off, the backtested behaviour)
    min_one_lot_max_risk_pct: float = Field(default=0.0, ge=0.0, le=10.0)
    # Portfolio crash cap: summed worst-case loss of every open structure plus the new one if
    # the market gaps through all strikes on one side, as % of capital (0 = off)
    max_crash_loss_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    # Gap used by the crash stress for structures with uncovered short legs (a naked strangle
    # has no "beyond every strike" floor): loss if spot gaps this far past the outermost strike
    crash_gap_pct: float = Field(default=10.0, gt=0.0, le=50.0)
    # Strategies allowed to open undefined-risk (naked short) plans. Sized on the plan's
    # premium-stop loss and capped by the plan's lots_cap; exempt from max_crash_loss_pct
    # (their 10% gap loss is shown on the alert instead) and left out of the crash book that
    # other entries are checked against. Empty = no naked trades (the default).
    naked_strategies: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_windows(self) -> RiskConfig:
        start = _parse_hhmm(self.entry_start_ist)
        end = _parse_hhmm(self.entry_end_ist)
        squareoff = _parse_hhmm(self.auto_squareoff_ist)
        if start >= end:
            raise ValueError("entry_start_ist must be earlier than entry_end_ist")
        if end >= squareoff:
            raise ValueError("entry_end_ist must be earlier than auto_squareoff_ist")
        if self.max_risk_per_trade_pct > self.max_daily_drawdown_pct:
            raise ValueError("max_risk_per_trade_pct cannot exceed max_daily_drawdown_pct")
        return self


class RoleModelConfig(BaseModel):
    backend: Literal["codex_cli", "claude_sdk", "litellm"] = "codex_cli"
    model: str = "gpt-5.2"
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    timeout_seconds: float = Field(default=90.0, gt=5.0)


class FallbackLLMConfig(RoleModelConfig):
    backend: Literal["codex_cli", "claude_sdk", "litellm"] = "litellm"
    model: str = "gemini/gemini-2.5-flash"
    daily_budget_inr: float = Field(default=50.0, ge=0.0)


class LLMConfig(BaseModel):
    screener: RoleModelConfig = Field(default_factory=RoleModelConfig)
    trader: RoleModelConfig = Field(default_factory=RoleModelConfig)
    devils_advocate: RoleModelConfig = Field(default_factory=RoleModelConfig)
    fallback: FallbackLLMConfig = Field(default_factory=FallbackLLMConfig)
    enable_fallback: bool = True


class ChartsConfig(BaseModel):
    output_dir: str = "data/charts"
    style: str = "nightclouds"
    lookback_15m: int = Field(default=60, ge=10)
    lookback_5m: int = Field(default=75, ge=10)
    level_visibility_pct: float = Field(default=2.5, gt=0.1, le=20.0)


class StorageConfig(BaseModel):
    recordings_dir: str = "data/recordings"
    sqlite_path: str = "data/state.db"
    events_path: str = "config/events.yaml"


class ShadowBookConfig(BaseModel):
    """A strategy set scored live without alerts (see runtime/shadow.py)."""

    name: str = Field(pattern=r"^[A-Z0-9_]+$")
    strategies: list[str] = Field(min_length=1)
    # PlaybookParams overrides, e.g. {"sc_bear_side": true}
    params: dict[str, object] = Field(default_factory=dict)
    # underlyings to score; None = the live rules_symbols. Others (e.g. SENSEX) are fetched
    # and recorded for the shadow book only.
    symbols: list[str] | None = None
    # selected-leg bid-ask spread cap for this book (None = liquidity.max_bid_ask_spread_pct)
    max_spread_pct: float | None = Field(default=None, gt=0.0, le=20.0)

    @model_validator(mode="after")
    def _known(self) -> ShadowBookConfig:
        from dataclasses import fields

        from ai_automator.strategies.playbook import BACKTEST_ONLY, STRATEGIES, PlaybookParams

        unknown = [s for s in self.strategies if s not in STRATEGIES]
        if unknown:
            raise ValueError(f"shadow book {self.name}: unknown strategies {unknown}")
        offline = [s for s in self.strategies if s in BACKTEST_ONLY]
        if offline:
            raise ValueError(f"shadow book {self.name}: {offline} are backtest-only")
        from ai_automator.backtest.engine import INDEX_SYMBOLS

        if self.symbols is not None:
            self.symbols = [s.upper() for s in self.symbols]
            bad_sym = [s for s in self.symbols if s not in INDEX_SYMBOLS]
            if not self.symbols or bad_sym:
                raise ValueError(f"shadow book {self.name}: symbols must be indices, not {bad_sym}")
        names = {f.name for f in fields(PlaybookParams)}
        bad = [k for k in self.params if k not in names or k == "enabled"]
        if bad:
            raise ValueError(f"shadow book {self.name}: unknown playbook params {bad}")
        return self


class RuntimeConfig(BaseModel):
    # "rules": deterministic multi-regime playbook (backtested); "ai": LLM debate graph
    decision_engine: Literal["ai", "rules"] = "ai"
    rules_symbols: list[str] = Field(default_factory=lambda: ["NIFTY", "BANKNIFTY"])
    rules_strategies: list[str] | None = None  # None = playbook defaults
    # live daemon: also record rules_symbols candles + chains for later backtests
    record_sessions: bool = False
    record_interval_seconds: int = Field(default=300, ge=60, le=3600)
    enable_final_synthesis: bool = True
    bypass_screener: bool = False
    enable_live_context: bool = True
    enable_event_wakeups: bool = True
    auto_track_advisories: bool = True
    premarket_ping_ist: str = "08:55"
    # Wall-clock time after which positional (NRML) ENTRY alerts are not sent: a late cycle
    # (restart, slow fetch) could otherwise alert a minute before the 15:30 close, too late to
    # place 2-4 legs by hand. Exit alerts are unaffected. None = no cutoff.
    positional_entry_send_cutoff_ist: str | None = None
    feed_disconnect_alert_seconds: int = Field(default=30, ge=5, le=300)
    # Shadow books: score other strategies / parameter variants on the live data with the
    # live entry and exit rules, never alerting. One SQLite file per book in shadow_dir.
    shadow_books: list[ShadowBookConfig] = Field(default_factory=list)
    shadow_dir: str = "data/shadow"

    @model_validator(mode="after")
    def _no_backtest_only_live(self) -> RuntimeConfig:
        from ai_automator.strategies.playbook import BACKTEST_ONLY

        offline = [s for s in self.rules_strategies or [] if s in BACKTEST_ONLY]
        if offline:
            raise ValueError(f"rules_strategies {offline} are backtest-only")
        return self

    @model_validator(mode="after")
    def _unique_shadow_names(self) -> RuntimeConfig:
        names = [b.name for b in self.shadow_books]
        if len(names) != len(set(names)):
            raise ValueError("shadow_books names must be unique")
        return self


class TelegramConfig(BaseModel):
    enabled: bool = False
    bot_token_env: str = "TELEGRAM_BOT_TOKEN"
    chat_id_env: str = "TELEGRAM_CHAT_ID"


class ExecutionConfig(BaseModel):
    market_protection_pct: float = Field(default=1.5, ge=0.5, le=5.0)
    default_tick_size: float = Field(default=0.05, gt=0.0)
    product: Literal["MIS"] = "MIS"


class AppConfig(BaseModel):
    upstox: UpstoxConfig = Field(default_factory=UpstoxConfig)
    collateral: CollateralConfig = Field(default_factory=CollateralConfig)
    liquidity: LiquidityConfig = Field(default_factory=LiquidityConfig)
    expiry: ExpiryConfig = Field(default_factory=ExpiryConfig)
    scanner: ScannerConfig = Field(default_factory=ScannerConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    charts: ChartsConfig = Field(default_factory=ChartsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)


def load_config(path: Path | str = "config/settings.yaml") -> AppConfig:
    """Load and validate application configuration from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)
