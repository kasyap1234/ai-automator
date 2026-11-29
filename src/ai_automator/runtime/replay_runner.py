"""Chronological bar-by-bar Historical Replay runner over pure-real Parquet sessions."""

from __future__ import annotations

from datetime import date, time

from pydantic import BaseModel, Field

from ai_automator.config import AppConfig
from ai_automator.data.replay_provider import ParquetReplayProvider
from ai_automator.interfaces.telegram import StrategyAdvisory
from ai_automator.models import Timeframe
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator


def _parse_hhmm(value: str) -> time:
    hh, mm = value.strip().split(":")
    return time(hour=int(hh), minute=int(mm))


class ReplaySummary(BaseModel):
    session_dir: str
    trading_date: date
    bars_processed: int
    cycles_run: int
    take_trade_count: int = 0
    no_trade_after_debate_count: int = 0
    risk_blocked_count: int = 0
    vetoed_count: int = 0
    advisories: list[StrategyAdvisory] = Field(default_factory=list)


class HistoricalReplayRunner:
    """Steps bar-by-bar through a recorded Parquet session without lookahead."""

    def __init__(
        self,
        provider: ParquetReplayProvider,
        orchestrator: TradingEngineOrchestrator,
        config: AppConfig,
    ) -> None:
        self.provider = provider
        self.orchestrator = orchestrator
        self.config = config

    async def run_session(
        self,
        trading_date: date | None = None,
        render_charts: bool = False,
        decision_every_n_bars: int = 1,
        skip_outside_entry_window: bool = False,
    ) -> ReplaySummary:
        all_ts = self.provider.iter_timestamps(Timeframe.M15)
        if not all_ts:
            raise ValueError(f"No 15m timestamps found in {self.provider.session_dir}")

        target_date = trading_date or max(ts.date() for ts in all_ts)
        day_ts = [ts for ts in all_ts if ts.date() == target_date]
        if not day_ts:
            raise ValueError(f"No 15m bars found for date {target_date}")

        cycles_run = 0
        take_trade_count = 0
        no_trade_after_debate_count = 0
        risk_blocked_count = 0
        vetoed_count = 0
        all_advisories: list[StrategyAdvisory] = []

        entry_start = _parse_hhmm(self.config.risk.entry_start_ist)
        entry_end = _parse_hhmm(self.config.risk.entry_end_ist)

        for idx, ts in enumerate(day_ts):
            self.provider.clock.set(ts)
            now_t = ts.timetz().replace(tzinfo=None)
            in_window = entry_start <= now_t <= entry_end
            run_ai = ((decision_every_n_bars <= 1) or (idx % decision_every_n_bars == 0)) and (
                in_window or not skip_outside_entry_window
            )
            if not run_ai:
                continue

            cycles_run += 1
            res = await self.orchestrator.run_decision_cycle(
                now_ist=ts,
                render_charts=render_charts,
            )
            if res.decision is not None and res.decision.final_status == "VETOED":
                vetoed_count += 1
            for adv in res.advisories:
                all_advisories.append(adv)
                if adv.verdict_label == "TAKE_TRADE":
                    take_trade_count += 1
                elif adv.verdict_label == "NO_TRADE_AFTER_DEBATE":
                    no_trade_after_debate_count += 1
                elif adv.verdict_label == "NO_TRADE_RISK_GATE":
                    risk_blocked_count += 1

        return ReplaySummary(
            session_dir=str(self.provider.session_dir),
            trading_date=target_date,
            bars_processed=len(day_ts),
            cycles_run=cycles_run,
            take_trade_count=take_trade_count,
            no_trade_after_debate_count=no_trade_after_debate_count,
            risk_blocked_count=risk_blocked_count,
            vetoed_count=vetoed_count,
            advisories=all_advisories,
        )
