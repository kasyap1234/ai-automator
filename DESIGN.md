# NSE F&O Advisory Bot — System Design

## What it does

A daemon reads Upstox market data for NSE index options, runs a deterministic rules playbook,
and sends entry and exit advice to Telegram. The operator places and closes the trades by hand
and reports the result with `/closed`. The bot places no broker orders.

The project began as an LLM "discretionary trader" (OpenAlgo/Zerodha, a scan-debate-critique
graph, intraday MIS). That design was dropped: the backtested rules playbook replaced the LLM,
and the intraday strategies lost in 2 of 3 test periods. The old code was removed; it is in
git history before the `remove-old-code` branch.

## Live book

Set in `config/settings.yaml` (`runtime.rules_strategies`, `runtime.rules_symbols`):

- **SWING_CREDIT** on NIFTY and BANKNIFTY. Positional (NRML) credit spreads, 2-5 days to
  expiry: bull put spreads and iron condors only (no bear call spreads), shorts about 0.8
  expected moves from spot, sold only when ATM IV is at least 11.

FAR_STRANGLE (a naked far-OTM weekly NIFTY strangle, the only undefined-risk strategy the gate
accepts via `risk.naked_strategies`) was live on 2026-12-05 only. It now runs as the FS_NIFTY
shadow book: after the 2026-12-05 audit fixes its backtest edge was about zero
(`docs/strategy-review-audit-2026-12-05.md`).

Why these and not others: `docs/strategy-review-*.md`. Other strategies are scored forward
without alerts as shadow books (`docs/shadow-books.md`).

## Decision path

One strategy implementation serves live trading and backtests:

1. `strategies/playbook.py`: `build_context` → `generate_intents` → `build_plan_from_intent`,
   plus a coded checklist (event risk, trend conflict, OI wall room, repeat stop-outs).
2. `risk/gate.py` `RiskGate` sizes and approves every plan:
   - per-trade and daily loss limits;
   - concurrency and correlation limits;
   - collateral use;
   - risk:reward and charges;
   - a crash cap on the combined loss of all open structures in a one-way gap.
   Every selected leg must also pass the bid/ask spread and the OI and volume floors (in lots).
3. Live: `strategies/live_engine.py` runs the playbook on Upstox data, and
   `runtime/orchestrator.py` records the advisory and sends it.
   Backtest: `backtest/engine.py` runs the playbook on a `PlaybookMarket`. Multi-year tests use
   `backtest/daily_market.py`, built from NSE bhavcopies.

## Live daemon schedule (IST, NSE sessions only)

- **08:55:** pre-market feed check.
- **Every 15 minutes:** a decision cycle. Positional entries come only from the 15:15 slot, and
  no entry alert is sent after 15:22 wall-clock time.
- **Every 30 s while F&O is open:** exit checks on open advisories: spot stop, premium
  target/stop, and time exits counted in NSE sessions.
- **Every 5 minutes:** candles and option chains saved to `data/recordings/live/<date>/`.
- **F&O close:** taken from `market_calendar.fo_close_time`. It is 15:30, and 15:45 from
  2026-12-07.

## Advisory safety

Details: `docs/advisory-operations.md`.

- An entry is saved before it is sent. An exit request and its Telegram outbox row are written
  in one transaction.
- Exposure stays reserved, and new entries are blocked, until the operator confirms the close
  with `/closed ID NET_PNL_INR`.
- Prices are executable bid/ask, never LTP. Missing quotes block entries instead of being
  guessed.

## Deployment and review

- **Deployment:** a systemd service on a GCP e2-micro VM (`deploy/README.md`). Secrets live in
  `/etc/ai-automator.env`, and state in `data/state.db`.
- **Live vs backtest:** `deploy/compare-live.sh` replays the live window in the daily backtest
  and pairs trades.
- **Review rule:** judge the live book and each shadow book after about 40 trades or 6 months.
  Stop the live book if the realised edge per trade is at or below zero.
