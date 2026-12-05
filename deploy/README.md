# Deploying the live advisory daemon on a GCP VM

The daemon only reads market data (Upstox) and sends Telegram alerts. It places no orders.
All market times are computed in IST inside the code, so the VM's timezone does not matter
(setting it to IST just makes the logs easier to read).

## 1. VM

- Current VM: `instance-20261122-144735` (e2-micro, us-central1-f, Debian 13), user `kasyap`,
  code in `/opt/ai-automator`, secrets in `/etc/ai-automator.env`. The steps below are for a fresh VM;
  `deploy/ai-automator.service` is the unit installed there (adjust `User` on a new VM).
- No inbound ports are needed: Telegram is polled, nothing listens.

```bash
sudo timedatectl set-timezone Asia/Kolkata
sudo mkdir -p /opt/ai-automator && sudo chown $USER:$USER /opt/ai-automator
```

## 2. Code and Python

From your machine (the repo has no git remote, and the VM has no rsync), stream a tarball:

```bash
tar czf - --exclude=.venv --exclude=.git --exclude=data/nse_bhavcopy --exclude='data/benchmark_work*' \
  --exclude=data/recordings --exclude='data/*.db' --exclude='data/*.json' . \
  | gcloud compute ssh instance-20261122-144735 --zone us-central1-f \
      --command 'tar xzf - -C /opt/ai-automator'
```

Then on the VM:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd /opt/ai-automator && ~/.local/bin/uv sync --frozen --no-dev
```

## 3. Secrets

```bash
sudo cp deploy/ai-automator.env.example /etc/ai-automator.env
sudo nano /etc/ai-automator.env       # UPSTOX_ACCESS_TOKEN, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
sudo chown root:$USER /etc/ai-automator.env && sudo chmod 640 /etc/ai-automator.env
```

Use an Upstox **Analytics Token** (about a year of validity). A normal daily login token expires
around 03:30 IST and the next morning's pre-market check would fail.

## 4. Check before going live

```bash
cd /opt/ai-automator
set -a; . /etc/ai-automator.env; set +a
.venv/bin/ai-automator check-setup
```

Every line should say `[OK]`, and a "Setup check" message should arrive in Telegram. This works
when the market is closed too.

## 5. Run as a service

```bash
sudo cp deploy/ai-automator.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ai-automator
journalctl -u ai-automator -f
```

On start the bot sends **"Advisory daemon online"**. Then on weekdays:

- 08:55 IST: pre-market feed check message.
- 09:30 to 15:15 IST: a decision every 15 minutes (20 s after each boundary). A slot missed by
  a restart is still decided, on the bars as of its boundary, until the next slot is due.
  Only the positional (NRML) strategies are enabled (`runtime.rules_strategies`). Since
  2026-11-30 their entry alerts come only from the **15:15 slot** (sent at about 15:15:20),
  the time the daily backtest decides (`risk.swing_entry_start_ist: "15:15"`; before, the
  14:45 and 15:00 slots could fire too). No entry alert is sent after **15:22** wall-clock
  time (`runtime.positional_entry_send_cutoff_ist`), even from a slot recovered late after a
  restart; it is logged as suppressed instead. Exit alerts are not affected. The intraday
  strategies stay off: they lost in 2 of 3 periods of the Jul-Nov 2026 test.
  `journalctl` shows each cycle's duration ("Decision cycle 15:15 (NNs)"): if the 15:15 cycle
  regularly takes more than ~3 minutes, move the cutoff later.
  Since 2026-11-30 SWING_CREDIT sells only bull put spreads and condors (no bear call spreads;
  they lost in 2010-19 and 2020-26), and the risk gate caps what all open structures plus the
  new one would lose together in a one-way gap (`risk.max_crash_loss_pct`). See
  `docs/strategy-review-2026-11-30.md`.
- 09:10 to 5 minutes after the F&O close (15:35; from 2026-12-07 15:50 IST): candles + option
  chains for `rules_symbols` are saved every 5 minutes to `data/recordings/live/<date>/`
  (`runtime.record_sessions`), to re-test intraday ideas later.
- 09:15 to the F&O close (15:30; from 2026-12-07 15:45 IST, `market_calendar.fo_close_time`):
  exit alerts for tracked advisories (stop, target, premium target/stop, positional time
  exits, 15:10 intraday squareoff), checked every 30 s.
- Shadow books (`runtime.shadow_books`, `docs/shadow-books.md`): other strategies and
  SWING_CREDIT variants scored on the same data with the live rules, never alerted, in
  `data/shadow/<NAME>.db`. Summary: `.venv/bin/ai-automator shadow-report`.
- NSE's cash closing auction (15:15-15:30; from 2026-12-07 15:30-15:40) freezes index values
  while options keep trading: spot stops see the last pre-auction value, then the auction
  close (the official close the backtest uses); premium exits stay live throughout.
  Exit alerts include the estimated rupee P&L from live leg bid/ask (also saved as
  `est_pnl_inr` in `data/state.db`); "Spot R" only measures the spot move against the stop.

Telegram commands from the configured chat: `/status`, `/pause`, `/resume`, `/took [SYMBOL]`,
`/closed ID NET_PNL_INR` (confirm you closed every leg of advisory ID, with the whole trade's
net rupee P&L after charges; exposure stays reserved until then). See
`docs/advisory-operations.md`.

All schedules skip NSE holidays (list from Upstox's public holiday endpoint, refreshed daily
into `data/market_holidays.json`; 2026 bundled). Positional time exits count NSE sessions.

## Before trading on the alerts

- Position sizes assume `upstox.paper_cash_inr` + `upstox.paper_collateral_inr` in
  `config/settings.yaml` (now 5 L + 5 L). Set them to your real capital.
- Every TAKE_TRADE alert is auto-tracked as if you took it (`runtime.auto_track_advisories`).
- Updating: stop the service first (never run two versions against one `data/state.db`),
  back up the DB with `python3 -c "import sqlite3; s=sqlite3.connect('data/state.db');
  d=sqlite3.connect('data/state.db.bak-DATE'); s.backup(d)"`, keep a copy of the old code,
  copy the new code, `uv sync --frozen --no-dev`, `sudo systemctl start ai-automator`.
  State survives restarts; open positional advisories keep being tracked. New tables and
  columns are added on first start; the previous code ignores them, so rollback is
  restoring the old code (and, if needed, the DB backup).

## Live vs backtest comparison

Run on your machine, not the VM (the backtest needs about 2 GB of RAM):

```bash
deploy/compare-live.sh            # live window from 2026-12-01, the first positional session
deploy/compare-live.sh 2027-01-01 # or from another start date
```

It copies the VM's `data/state.db` to `data/live_state.db`, downloads new NSE bhavcopy days,
rebuilds `data/nse_bhavcopy/fo_daily.parquet`, then runs `ai-automator compare-live`. That
replays the same sessions in the daily backtest with the live settings (intraday stops
"anchored", as live stops credit spreads intraday) and pairs trades on entry date, index and
strategy. The report is printed and saved to `data/live_compare/<date>.txt` and `.csv`.

What to look at, in order:
- **Signals**: trades only one side took. Some are expected (live decides at 15:15 on live
  quotes and the bars up to 15:15; the backtest at "15:15" on the bhavcopy close, i.e. the
  full session, with a modelled spread), but most signals should appear in both. An entry
  suppressed by the 15:22 cutoff shows up as backtest-only.
- **Entry credit per unit, live minus backtest**: negative means real quotes pay less than the
  backtest assumes (wider spreads than its 0.4% half-spread).
- **P&L per lot, live vs backtest** on trades closed in both: the gap is the backtest's
  optimism (or pessimism). Both are before charges. Live P&L is estimated from leg bid/ask at
  the exit alert, so it assumes you closed at that moment.
