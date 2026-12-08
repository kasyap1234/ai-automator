"""CLI: live advisory daemon, setup check, live-vs-backtest comparison, shadow books."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path

from ai_automator.config import AppConfig, load_config
from ai_automator.data.upstox_provider import UpstoxDataProvider
from ai_automator.interfaces.telegram import NullNotifier, TelegramNotifier
from ai_automator.risk.gate import RiskGate
from ai_automator.risk.state_store import RiskStateStore
from ai_automator.runtime.live_runner import LiveSessionRecorderLoop, LiveTradingDaemon
from ai_automator.runtime.orchestrator import TradingEngineOrchestrator


def _build_orchestrator(cfg: AppConfig, provider) -> TradingEngineOrchestrator:
    notifier = TelegramNotifier(cfg.telegram) if cfg.telegram.enabled else NullNotifier()
    return TradingEngineOrchestrator(
        config=cfg,
        provider=provider,
        risk_gate=RiskGate(cfg.risk, cfg.collateral, cfg.execution),
        risk_store=RiskStateStore(cfg.storage.sqlite_path),
        notifier=notifier,
    )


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
            )
            return await loop.run_forever(
                market_hours_only=not ignore_market_hours, max_snapshots=max_snapshots
            )
        finally:
            await provider.close()

    stats = asyncio.run(_run())
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_run_live(config_path: str) -> int:
    cfg = load_config(config_path)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs every request URL at INFO; Telegram URLs carry the bot token
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if cfg.telegram.enabled and not (
        os.getenv(cfg.telegram.bot_token_env) and os.getenv(cfg.telegram.chat_id_env)
    ):
        # otherwise every advisory is silently auto-tracked as taken without being delivered
        logging.error(
            "telegram.enabled but %s / %s not set; refusing to run unseen advisories",
            cfg.telegram.bot_token_env,
            cfg.telegram.chat_id_env,
        )
        return 2
    provider = UpstoxDataProvider(cfg.upstox)
    orchestrator = _build_orchestrator(cfg, provider)
    telegram = (
        orchestrator.notifier if isinstance(orchestrator.notifier, TelegramNotifier) else None
    )
    daemon = LiveTradingDaemon(
        orchestrator=orchestrator,
        config=cfg,
        telegram_notifier=telegram,
    )

    recorder = (
        LiveSessionRecorderLoop(
            provider=provider,
            recordings_root=Path(cfg.storage.recordings_dir) / "live",
            interval_seconds=cfg.runtime.record_interval_seconds,
            symbols=list(
                dict.fromkeys(
                    [*cfg.runtime.rules_symbols]
                    + [s for b in cfg.runtime.shadow_books for s in (b.symbols or [])]
                )
            ),
            include_breadth=False,
        )
        if cfg.runtime.record_sessions
        else None
    )

    async def _record_forever() -> None:
        assert recorder is not None
        try:
            await recorder.run_forever(market_hours_only=True)
        except Exception as exc:  # recording must never take the advisory daemon down
            logging.getLogger(__name__).warning("Session recorder stopped: %s", exc)

    async def _run() -> None:
        rec_task = asyncio.create_task(_record_forever()) if recorder is not None else None
        try:
            await daemon.run()
        finally:
            if rec_task is not None:
                rec_task.cancel()
            await provider.close()
            if telegram is not None:
                await telegram.close()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    return 0


def _cmd_check_setup(config_path: str) -> int:
    """Pre-deployment check: Upstox token + data endpoints + Telegram delivery."""
    cfg = load_config(config_path)
    provider = UpstoxDataProvider(cfg.upstox)
    results: list[tuple[str, bool, str]] = []

    async def _run() -> None:
        try:
            ok = await provider.ping()
            results.append(("Upstox token / market quote", ok, cfg.upstox.access_token_env))
            for sym in cfg.runtime.rules_symbols:
                try:
                    d5 = await provider.get_candles(sym, "5m", limit=5)
                    d1 = await provider.get_candles(sym, "1d", limit=300)
                    exps = await provider.get_available_expiries(sym)
                    chain = await provider.get_option_chain(sym, exps[0]) if exps else None
                    detail = (
                        f"5m last {d5.index[-1] if not d5.empty else 'NONE'}, "
                        f"{len(d1)} daily bars, next expiry {exps[0] if exps else 'NONE'}, "
                        f"chain {len(chain.contracts) if chain else 0} contracts "
                        f"(lot {chain.contracts[0].lot_size if chain and chain.contracts else '?'})"
                    )
                    good = not d5.empty and len(d1) >= 150 and chain is not None
                    results.append((f"{sym} data", good, detail))
                except Exception as exc:
                    results.append((f"{sym} data", False, str(exc)[:200]))
            if cfg.telegram.enabled:
                tg = TelegramNotifier(cfg.telegram)
                try:
                    if not tg.bot_token or not tg.chat_id:
                        raise RuntimeError(
                            f"set {cfg.telegram.bot_token_env} and {cfg.telegram.chat_id_env}"
                        )
                    await tg.send_alert("Setup check", "Telegram delivery works.", urgent=False)
                    results.append(("Telegram send", True, f"chat {tg.chat_id}"))
                except Exception as exc:
                    results.append(("Telegram send", False, str(exc)[:200]))
                finally:
                    await tg.close()
            else:
                results.append(("Telegram send", False, "telegram.enabled is false in config"))
        finally:
            await provider.close()

    asyncio.run(_run())
    for name, ok, detail in results:
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    return 0 if all(ok for _, ok, _ in results) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-automator",
        description="NSE F&O rules-playbook advisory bot (Upstox data, Telegram alerts)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser(
        "record-session",
        help="Record live Upstox candles, option chains & breadth into Parquet for replay",
    )
    p_rec.add_argument("--config", default="config/settings.yaml")
    p_rec.add_argument("--session-dir", default=None)
    p_rec.add_argument("--interval-seconds", type=int, default=300)
    p_rec.add_argument("--max-snapshots", type=int, default=None)
    p_rec.add_argument("--ignore-market-hours", action="store_true")

    p_live = sub.add_parser(
        "run-live",
        help="Start live Upstox advisory daemon (15m cycles + Telegram strategy alerts)",
    )
    p_live.add_argument("--config", default="config/settings.yaml")

    p_chk = sub.add_parser(
        "check-setup",
        help="Verify Upstox token, market-data endpoints and Telegram delivery",
    )
    p_chk.add_argument("--config", default="config/settings.yaml")

    p_cmp = sub.add_parser(
        "compare-live",
        help="Replay the live window in the daily backtest and match alerts trade by trade",
    )
    p_cmp.add_argument("--config", default="config/settings.yaml")
    p_cmp.add_argument("--db", default="data/live_state.db", help="Copy of the VM's state.db")
    p_cmp.add_argument("--dataset", default="data/nse_bhavcopy/fo_daily.parquet")
    p_cmp.add_argument("--start", default="2026-12-01", help="First live session (YYYY-MM-DD)")
    p_cmp.add_argument("--end", default=None, help="Last session (default: dataset end)")
    p_cmp.add_argument("--csv", default="data/live_compare/latest.csv")

    p_sh = sub.add_parser(
        "shadow-report", help="Summarise the shadow books (strategies scored without alerts)"
    )
    p_sh.add_argument("--config", default="config/settings.yaml")
    p_sh.add_argument("--dir", default=None, help="Shadow dir (default: runtime.shadow_dir)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "record-session":
        return _cmd_record_session(
            config_path=args.config,
            session_dir=args.session_dir,
            interval_seconds=args.interval_seconds,
            max_snapshots=args.max_snapshots,
            ignore_market_hours=args.ignore_market_hours,
        )
    if args.command == "run-live":
        return _cmd_run_live(config_path=args.config)
    if args.command == "check-setup":
        return _cmd_check_setup(config_path=args.config)
    if args.command == "compare-live":
        from datetime import date as _date
        from pathlib import Path as _Path

        from ai_automator.backtest.live_compare import compare

        print(
            compare(
                args.config,
                _Path(args.db),
                args.dataset,
                _date.fromisoformat(args.start),
                _date.fromisoformat(args.end) if args.end else None,
                _Path(args.csv) if args.csv else None,
            )
        )
        return 0
    if args.command == "shadow-report":
        from ai_automator.runtime.shadow import shadow_report

        cfg = load_config(args.config)
        print(
            shadow_report(
                args.dir or cfg.runtime.shadow_dir,
                Path(cfg.storage.recordings_dir) / "live",
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
