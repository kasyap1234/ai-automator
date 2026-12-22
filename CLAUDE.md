# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is now

An NSE F&O **advisory** bot. A daemon reads Upstox market data, runs a deterministic rules
playbook, and sends entry and exit advice to Telegram. It places **no broker orders**.

`DESIGN.md` describes the current system. The project started as an LLM trader
(OpenAlgo/Zerodha, a scan-debate graph, intraday MIS). That code was removed and is only in
git history: the `agents/`, `scanner/` and `charts/` packages, the replay runner and the
Upstox Black-Scholes backfill. What runs live today:
- Positional (NRML) strategies only: `runtime.rules_strategies` in `config/settings.yaml`.
- Symbols: `rules_symbols` (NIFTY, BANKNIFTY).
- Deployment: a systemd service on a GCP VM (`deploy/README.md`).

The playbook holds only the live strategy and the ones scored by shadow books. Rejected
strategies (intraday, calendars, condor variants, the SWING_CREDIT ladder) and the MCX and
stock-factor research scripts were removed on 2026-12-22: their code is at commit 3915077 and
their results in `docs/strategy-review-*.md`. The MIS squareoff path in the live daemon and the
0DTE scripts are still in the code; no live strategy uses them.

## Commands

Uses `uv`, Python 3.12, and a src layout (`src/ai_automator`).

```bash
uv sync                                   # install, including the dev group
uv run python -m pytest                   # all tests
uv run python -m pytest tests/test_far_strangle.py::test_name -q   # one test
uv run ruff check . && uv run ruff format .
```

Run the tests with `python -m pytest`, not bare `uv run pytest`: some test modules import from
`tests.*` (for example `tests.sample_recording`), and that import needs the repo root on
`sys.path`.

CLI (`ai-automator`, `src/ai_automator/cli.py`). Every subcommand takes
`--config config/settings.yaml`.
- `run-live`: the live daemon (systemd runs this). `check-setup` checks the Upstox token,
  the endpoints and Telegram delivery.
- `compare-live`: replays the live window in the daily backtest and matches trades. Wrapped
  by `deploy/compare-live.sh`, which pulls the VM's `state.db` first. Run it locally: it needs
  about 2 GB of RAM.
- `shadow-report`: summarises the shadow books.
- `record-session`: a standalone recorder. The daemon already records when
  `runtime.record_sessions` is on.

Research backtests run as modules (each module's docstring documents its arguments):
```bash
uv run python -m ai_automator.data.nse_bhavcopy download --start 2024-07-08   # raw bhavcopies
uv run python -m ai_automator.data.nse_bhavcopy build     # -> data/nse_bhavcopy/fo_daily.parquet
uv run python -m ai_automator.backtest.far_strangle NIFTY,BANKNIFTY <stop_slip> <entry_haircut>
uv run python -m ai_automator.backtest.ohlc_straddle
uv run python -m ai_automator.backtest.zero_dte_check ...
```
Multi-year playbook backtests have no CLI. Call
`run_playbook_backtest(DailyMarket(dataset, symbols=...), app_cfg, EngineConfig(params=PlaybookParams(enabled=...)))`
from Python. The strategy-review docs give the exact setups they used.

## Architecture

**One strategy code path for live and backtest.** `strategies/playbook.py` holds every
strategy (`build_context` → `generate_intents` → `build_plan_from_intent`), plus a coded
checklist. Two callers use it:
- `strategies/live_engine.py` runs it against a `MarketDataProvider` (Upstox live, or Parquet
  replay).
- `backtest/engine.py` (`run_playbook_backtest`) runs it against a `PlaybookMarket`.

Both size and approve every trade through the same `risk/gate.py` `RiskGate`. When you change
a strategy, change the playbook and the backtest follows. Do not fork logic into either caller.

**Backtest markets.**
- `backtest/daily_market.py` `DailyMarket` builds a duck-typed `PlaybookMarket` from NSE
  bhavcopy. Each day has two snapshots: 09:15 open and 15:15 close.
- Bhavcopy has no bid/ask, so the market models a half-spread around the traded price. It
  re-prices untraded contracts with Black-Scholes at the snapshot spot.
- Stops are checked only at the open and the close.
- The module docstring lists every approximation. Read it before you interpret results.
- Other `backtest/*.py` modules are standalone research scripts for single strategies (0DTE,
  far strangle).

**Books and naked risk.**
- `book_of(strategy)` maps each strategy to a position slot per underlying: premium,
  directional, naked, and others. Strategies in different books can be open together.
- Config validation rejects strategy names that are not in the playbook.
- Undefined-risk strategies pass the gate only if listed in `risk.naked_strategies`.
  `risk.max_crash_loss_pct` caps the loss of all open structures together in a one-way gap.

**Live daemon.** `runtime/live_runner.py` drives `runtime/orchestrator.py`:
- **Decision cycles** run every 15 minutes. Positional entries fire only from the 15:15 slot,
  and no entry is sent after `positional_entry_send_cutoff_ist` (15:22).
- **Exit checks** run every 30 s while F&O is open.
- **Recordings**: candles and option chains are saved every 5 minutes to
  `data/recordings/live/<date>/`.
- **Pre-market check** at 08:55.
- `interfaces/telegram.py` polls for commands: `/status`, `/pause`, `/resume`, `/took`,
  `/closed ID NET_PNL_INR`.

**Advisory lifecycle** (`runtime/advisory_tracker.py`, SQLite `data/state.db`):
- An entry is saved before it is sent. While delivery is uncertain it stays
  `ENTRY_UNCONFIRMED`.
- An exit creates `EXIT_REQUESTED` and a Telegram outbox row in the same transaction.
- Exposure stays reserved, and new entries stay blocked, until the operator sends `/closed`.
- Never substitute LTP for a missing bid/ask.
- `docs/advisory-operations.md` covers these invariants. Keep them when you edit the tracker
  or the orchestrator.

**Shadow books** (`runtime/shadow.py`, `runtime.shadow_books`, `docs/shadow-books.md`):
- Non-live strategies and parameter variants are scored on the live cycle's cached data, using
  the live entry and exit rules.
- Each book is one SQLite file, `data/shadow/<NAME>.db`. Books never send alerts.
- A shadow failure must never break the live cycle.
- When a book's rules change, give it a new name so its old results stay comparable.

**Time and calendar.**
- Code computes all market times in IST. The VM's timezone does not matter.
- `market_calendar.py` counts NSE sessions for positional time exits, from Upstox holidays
  cached in `data/market_holidays.json`.
- `fo_close_time` handles the move of the F&O close from 15:30 to 15:45 on 2026-12-07. Times
  that depend on the close must come from it, not from a hardcoded 15:30.

**Data.**
- Providers: `data/upstox_provider.py` (live) and `data/replay_provider.py` (Parquet, strictly
  zero-lookahead).
- `data/nse_bhavcopy.py` builds the daily dataset.
- All of `data/` is generated and mostly gitignored, as are `*.db` and `*.parquet`.

## Working conventions

- `config/settings.yaml` is the live configuration deployed to the VM. Its comments record
  why each live choice was made and which review doc backs it. Changing
  `rules_strategies`, `rules_symbols` or the risk limits is a trading decision for the user,
  not a refactor.
- `docs/strategy-review-*.md` holds the research record: findings, decision, reproduce
  notes. New backtest research gets a dated review doc in the same style.
- Deploying is manual (`deploy/README.md`): there is no git remote, so the code goes to
  `/opt/ai-automator` as a tarball streamed over `gcloud compute ssh`.
  - Stop the service before updating.
  - Back up `data/state.db` first.
  - Never run two versions against one `state.db`.
- Ruff: line length 100, rules `E,F,I,UP,B`.
