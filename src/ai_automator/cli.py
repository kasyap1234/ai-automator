"""CLI entrypoint for scanning, historical replay, Upstox recording, and Telegram advisory runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from datetime import date, datetime
from pathlib import Path

from ai_automator.agents.backends import LLMRouter, MockLLMBackend
from ai_automator.agents.graph import DiscretionaryTradingGraph
from ai_automator.agents.schemas import (
    CritiqueOutput,
    CritiqueVerdict,
    FinalDecisionOutput,
    MarketRegime,
    ProposedLeg,
    ScreenerOutput,
    TraderProposal,
    TraderTurnOutput,
)
from ai_automator.agents.tools import ToolCallRequest
from ai_automator.charts.renderer import MTFChartRenderer
from ai_automator.config import AppConfig, load_config
from ai_automator.data.events import EventCalendar
from ai_automator.data.live_context import LiveContextFetcher
from ai_automator.data.replay_provider import ParquetReplayProvider, ReplayClock
from ai_automator.data.upstox_backfill import backfill_upstox_range
from ai_automator.data.upstox_provider import UpstoxDataProvider
from ai_automator.execution_models import OrderSide, PositionDirection, TradeAction
from ai_automator.interfaces.telegram import NullNotifier, TelegramNotifier
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.live_runner import (
    LiveSessionRecorderLoop,
    LiveTradingDaemon,
    build_sample_smoke_recording,
    serialize_smoke_output,
)
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator
from ai_automator.runtime.replay_runner import HistoricalReplayRunner
from ai_automator.scanner.engine import FnOScannerEngine


def _build_orchestrator(
    cfg: AppConfig,
    provider,
    render_charts: bool = True,
    router: LLMRouter | None = None,
    enable_research_tools: bool = True,
    context_fetcher: LiveContextFetcher | None = None,
) -> TradingEngineOrchestrator:
    calendar = EventCalendar.from_yaml(cfg.storage.events_path)
    renderer = MTFChartRenderer(cfg.charts) if render_charts else None
    scanner = FnOScannerEngine(
        provider=provider,
        config=cfg,
        calendar=calendar,
        chart_renderer=renderer,
    )
    active_router = router or LLMRouter(cfg.llm)
    graph = DiscretionaryTradingGraph(
        router=active_router,
        max_research_steps=2,
        enable_final_synthesis=cfg.runtime.enable_final_synthesis,
        bypass_screener=cfg.runtime.bypass_screener,
    )
    risk_gate = RiskGate(cfg.risk, cfg.collateral, cfg.execution)
    risk_store = RiskStateStore(cfg.storage.sqlite_path)
    notifier = TelegramNotifier(cfg.telegram) if cfg.telegram.enabled else NullNotifier()
    return TradingEngineOrchestrator(
        config=cfg,
        provider=provider,
        scanner=scanner,
        graph=graph,
        risk_gate=risk_gate,
        risk_store=risk_store,
        notifier=notifier,
        enable_research_tools=enable_research_tools,
        context_fetcher=context_fetcher,
    )


def _cmd_scan(
    mode: str,
    config_path: str,
    recording_dir: str | None,
    as_of: str | None,
    render_charts: bool,
) -> int:
    cfg = load_config(config_path)
    calendar = EventCalendar.from_yaml(cfg.storage.events_path)
    renderer = MTFChartRenderer(cfg.charts) if render_charts else None

    if mode == "replay":
        if not recording_dir:
            raise ValueError("--recording-dir is required when --mode replay")
        as_of_dt = datetime.fromisoformat(as_of) if as_of else None
        clock = ReplayClock(as_of_dt) if as_of_dt else None
        provider = ParquetReplayProvider(Path(recording_dir), clock=clock)
        scanner = FnOScannerEngine(provider, cfg, calendar, renderer)
        report = asyncio.run(scanner.run_scan(as_of=as_of_dt, render_charts=render_charts))
    else:
        provider = UpstoxDataProvider(cfg.upstox)
        scanner = FnOScannerEngine(provider, cfg, calendar, renderer)

        async def _run_live_scan():
            try:
                return await scanner.run_scan(render_charts=render_charts)
            finally:
                await provider.close()

        report = asyncio.run(_run_live_scan())

    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0


def _cmd_replay_session(
    recording_dir: str,
    config_path: str,
    date_str: str | None,
    render_charts: bool,
) -> int:
    cfg = load_config(config_path)
    provider = ParquetReplayProvider(Path(recording_dir))
    orchestrator = _build_orchestrator(
        cfg=cfg,
        provider=provider,
        render_charts=render_charts,
    )
    runner = HistoricalReplayRunner(
        provider=provider,
        orchestrator=orchestrator,
        config=cfg,
    )
    target_date = date.fromisoformat(date_str) if date_str else None
    summary = asyncio.run(
        runner.run_session(
            trading_date=target_date,
            render_charts=render_charts,
        )
    )
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
    return 0


def _build_smoke_mock_router(cfg: AppConfig) -> LLMRouter:
    mock = MockLLMBackend(
        responses={
            ScreenerOutput: ScreenerOutput(
                market_regime=MarketRegime.TRENDING_BULL,
                regime_rationale="Broad F&O advance with index and banking confirmation",
                selected_symbols=["NIFTY"],
                skip_cycle=False,
            ),
            TraderTurnOutput: [
                TraderTurnOutput(
                    mode="RESEARCH",
                    tool_calls=[
                        ToolCallRequest(tool="get_sector_peers", arguments={"sector": "BANKING"}),
                    ],
                    reasoning="Verify banking confirmation before proposing NIFTY debit spread",
                ),
                TraderTurnOutput(
                    mode="PROPOSE",
                    proposals=[
                        TraderProposal(
                            should_trade=True,
                            underlying="NIFTY",
                            action=TradeAction.DEBIT_SPREAD,
                            direction=PositionDirection.BULLISH,
                            legs=[
                                ProposedLeg(symbol="NIFTY_24000_CE", side=OrderSide.BUY),
                                ProposedLeg(symbol="NIFTY_24200_CE", side=OrderSide.SELL),
                            ],
                            invalidation_price_low=23950.0,
                            target_underlying_price=24200.0,
                            estimated_margin_per_lot_inr=25_000.0,
                            confidence=0.84,
                            thesis="Bull Call debit spread aligned with HDFCBANK/RELIANCE strength",
                        )
                    ],
                    reasoning="Proceeding with NIFTY Bull Call debit spread",
                ),
            ],
            CritiqueOutput: CritiqueOutput(
                verdict=CritiqueVerdict.APPROVE,
                risk_flags=["Monitor 24200 Call OI wall"],
                counter_thesis="Clean R:R and liquid spread",
            ),
            FinalDecisionOutput: FinalDecisionOutput(
                should_trade=True,
                position_size_scale=1.0,
                counter_argument_rebuttal="24200 wall is our target cap, not a blocker",
                final_rationale="Proceeding with NIFTY Bull Call debit spread at full size",
            ),
        }
    )
    cfg.llm.enable_fallback = False
    return LLMRouter(cfg.llm, backends={"codex_cli": mock})


def _cmd_smoke_test(
    config_path: str,
    backend: str,
    work_dir: str | None,
) -> int:
    cfg = load_config(config_path)
    base = Path(work_dir) if work_dir else Path(cfg.storage.recordings_dir) / "smoke_test"
    base.mkdir(parents=True, exist_ok=True)
    cfg.charts.output_dir = str(base / "charts")
    cfg.storage.sqlite_path = str(base / "smoke.db")
    cfg.telegram.enabled = False
    cfg.runtime.decision_engine = "ai"  # this command exercises the (optional) AI debate path

    rec_dir, as_of = build_sample_smoke_recording(base / "recording")
    provider = ParquetReplayProvider(rec_dir, clock=ReplayClock(as_of))

    router: LLMRouter | None
    if backend == "mock":
        router = _build_smoke_mock_router(cfg)
    else:
        for role_cfg in (cfg.llm.screener, cfg.llm.trader, cfg.llm.devils_advocate):
            role_cfg.backend = backend  # type: ignore[assignment]
        router = LLMRouter(cfg.llm)

    orchestrator = _build_orchestrator(
        cfg=cfg,
        provider=provider,
        render_charts=True,
        router=router,
        enable_research_tools=True,
    )

    res = asyncio.run(orchestrator.run_decision_cycle(now_ist=as_of, render_charts=True))
    first_adv = res.advisories[0] if res.advisories else None
    summary = {
        "backend": backend,
        "timestamp": as_of.isoformat(),
        "recording_dir": str(rec_dir),
        "charts_dir": cfg.charts.output_dir,
        "decision_status": res.decision.final_status if res.decision else None,
        "research_calls": len(res.decision.research_trace) if res.decision else 0,
        "risk_approved": res.risk_verdict.approved if res.risk_verdict else None,
        "approved_lots": res.risk_verdict.approved_lots if res.risk_verdict else 0,
        "advisory_count": len(res.advisories),
        "advisory_verdict": first_adv.verdict_label if first_adv else None,
        "notes": res.notes,
    }
    print(serialize_smoke_output(summary))
    return 0


def _cmd_record_session(
    config_path: str,
    session_dir: str | None,
    interval_seconds: int,
    max_snapshots: int | None,
    ignore_market_hours: bool,
) -> int:
    cfg = load_config(config_path)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    provider = UpstoxDataProvider(cfg.upstox)

    async def _run() -> dict[str, int]:
        try:
            loop = LiveSessionRecorderLoop(
                provider=provider,
                session_dir=Path(session_dir) if session_dir else None,
                recordings_root=None if session_dir else Path(cfg.storage.recordings_dir),
                interval_seconds=interval_seconds,
                respect_market_hours=not ignore_market_hours,
            )
            return await loop.run(max_snapshots=max_snapshots)
        finally:
            await provider.close()

    stats = asyncio.run(_run())
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_backfill_upstox(
    config_path: str,
    out_dir: str,
    from_date: str,
    to_date: str,
    symbols: list[str] | None,
) -> int:
    cfg = load_config(config_path)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    token = os.getenv(cfg.upstox.access_token_env, "")
    summary = asyncio.run(
        backfill_upstox_range(
            access_token=token,
            output_dir=Path(out_dir),
            start_date=date.fromisoformat(from_date),
            end_date=date.fromisoformat(to_date),
            symbols=symbols,
        )
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


def _cmd_run_live(config_path: str) -> int:
    cfg = load_config(config_path)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    provider = UpstoxDataProvider(cfg.upstox)
    context_fetcher = LiveContextFetcher() if cfg.runtime.enable_live_context else None
    orchestrator = _build_orchestrator(
        cfg=cfg,
        provider=provider,
        render_charts=False,
        enable_research_tools=True,
        context_fetcher=context_fetcher,
    )
    telegram = (
        orchestrator.notifier if isinstance(orchestrator.notifier, TelegramNotifier) else None
    )
    daemon = LiveTradingDaemon(
        orchestrator=orchestrator,
        config=cfg,
        telegram_notifier=telegram,
    )

    async def _run() -> None:
        try:
            await daemon.run()
        finally:
            await provider.close()
            if context_fetcher is not None:
                await context_fetcher.close()
            if telegram is not None:
                await telegram.close()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    return 0


def _cmd_backtest_policy(
    config_path: str,
    recording_dir: str,
    signals_db: str | None,
    nifty_width: int,
    banknifty_width: int,
) -> int:
    from ai_automator.backtest.sim import (
        ExitPolicy,
        PolicyConfig,
        RecordedMarket,
        load_journal_signals,
        run_backtest,
    )

    cfg = load_config(config_path)
    mkt = RecordedMarket(recording_dir)
    signals = load_journal_signals(signals_db) if signals_db else None
    policy = PolicyConfig(
        name=Path(config_path).stem,
        risk=cfg.risk,
        exit=ExitPolicy(target_r=cfg.risk.min_target_r or 1.5),
        stop_atr_mult=cfg.risk.min_stop_atr_mult,
        spread_width_steps={"NIFTY": nifty_width, "BANKNIFTY": banknifty_width},
    )
    days = mkt.trading_days
    half = len(days) // 2
    out = {
        "all": run_backtest(mkt, cfg, policy, days, signals).summary(),
        "first_half": run_backtest(mkt, cfg, policy, days[:half], signals).summary(),
        "second_half": run_backtest(mkt, cfg, policy, days[half:], signals).summary(),
    }
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-automator",
        description="2-AI Debate + Final Synthesis NSE F&O Strategy Advisory Bot (Telegram)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Run one Stage-1 F&O universe scan and chart render")
    p_scan.add_argument("--mode", choices=["live", "replay"], default="replay")
    p_scan.add_argument("--config", default="config/settings.yaml")
    p_scan.add_argument("--recording-dir", default=None)
    p_scan.add_argument("--as-of", default=None, help="ISO timestamp for replay clock")
    p_scan.add_argument("--no-charts", action="store_true", help="Skip PNG chart rendering")

    p_rep = sub.add_parser("replay-session", help="Run chronological advisory Historical Replay")
    p_rep.add_argument("--recording-dir", required=True)
    p_rep.add_argument("--config", default="config/settings.yaml")
    p_rep.add_argument("--date", default=None, help="Trading date YYYY-MM-DD (defaults to latest)")
    p_rep.add_argument("--render-charts", action="store_true")

    p_smoke = sub.add_parser(
        "smoke-test",
        help="Run a synthetic end-to-end 2-AI debate & Telegram advisory smoke test",
    )
    p_smoke.add_argument("--config", default="config/settings.yaml")
    p_smoke.add_argument(
        "--backend",
        choices=["mock", "codex_cli", "claude_sdk", "litellm"],
        default="mock",
    )
    p_smoke.add_argument("--work-dir", default=None, help="Directory for smoke outputs")

    p_rec = sub.add_parser(
        "record-session",
        help="Record live Upstox candles, option chains & breadth into Parquet for replay",
    )
    p_rec.add_argument("--config", default="config/settings.yaml")
    p_rec.add_argument("--session-dir", default=None)
    p_rec.add_argument("--interval-seconds", type=int, default=300)
    p_rec.add_argument("--max-snapshots", type=int, default=None)
    p_rec.add_argument("--ignore-market-hours", action="store_true")

    p_bf = sub.add_parser(
        "backfill-upstox",
        help="Backfill multi-day Upstox candles & Black-Scholes option chains into Parquet",
    )
    p_bf.add_argument("--config", default="config/settings.yaml")
    p_bf.add_argument("--out-dir", required=True)
    p_bf.add_argument("--from-date", required=True, help="Start date YYYY-MM-DD")
    p_bf.add_argument("--to-date", required=True, help="End date YYYY-MM-DD")
    p_bf.add_argument("--symbols", default=None, help="Comma-separated symbols")

    p_bt = sub.add_parser(
        "backtest-policy",
        help="Backtest risk/exit/structure policy on recorded chains (real bid/ask + NSE costs)",
    )
    p_bt.add_argument("--config", default="config/settings.yaml")
    p_bt.add_argument("--recording-dir", required=True)
    p_bt.add_argument(
        "--signals-db",
        default=None,
        help="Benchmark journal SQLite to replay its entry signals (default: built-in signal)",
    )
    p_bt.add_argument("--nifty-width", type=int, default=8, help="Debit spread width, strikes")
    p_bt.add_argument("--banknifty-width", type=int, default=10)

    p_live = sub.add_parser(
        "run-live",
        help="Start live Upstox advisory daemon (15m cycles + Telegram strategy alerts)",
    )
    p_live.add_argument("--config", default="config/settings.yaml")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "scan":
        return _cmd_scan(
            mode=args.mode,
            config_path=args.config,
            recording_dir=args.recording_dir,
            as_of=args.as_of,
            render_charts=not args.no_charts,
        )
    if args.command == "replay-session":
        return _cmd_replay_session(
            recording_dir=args.recording_dir,
            config_path=args.config,
            date_str=args.date,
            render_charts=args.render_charts,
        )
    if args.command == "smoke-test":
        return _cmd_smoke_test(
            config_path=args.config,
            backend=args.backend,
            work_dir=args.work_dir,
        )
    if args.command == "record-session":
        return _cmd_record_session(
            config_path=args.config,
            session_dir=args.session_dir,
            interval_seconds=args.interval_seconds,
            max_snapshots=args.max_snapshots,
            ignore_market_hours=args.ignore_market_hours,
        )
    if args.command == "backfill-upstox":
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
        return _cmd_backfill_upstox(
            config_path=args.config,
            out_dir=args.out_dir,
            from_date=args.from_date,
            to_date=args.to_date,
            symbols=syms,
        )
    if args.command == "backtest-policy":
        return _cmd_backtest_policy(
            config_path=args.config,
            recording_dir=args.recording_dir,
            signals_db=args.signals_db,
            nifty_width=args.nifty_width,
            banknifty_width=args.banknifty_width,
        )
    if args.command == "run-live":
        return _cmd_run_live(config_path=args.config)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
