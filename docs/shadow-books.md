# Shadow books

Shadow books collect forward evidence for strategies that are not live, at no risk.
Nothing they do is sent to Telegram, and they cannot change the live book.

## What a shadow book does

- **Entries.** After each live decision cycle, every book runs on the same cached candles and
  option chains, using the live path:
  - playbook signal, then checklist, then leg liquidity checks, then `RiskGate`;
  - sizing against the book's own open trades and the same INR capital;
  - the same 15:15 entry slot and 15:22 send cutoff as live.
- **Exits.** Every live exit check (every 30 s while F&O is open) also runs the live exit rules
  on each book's open trades: spot stop, premium target/stop, expiry and max-hold time exits.
  A triggered exit closes at once at the leg bid/ask quoted then (`est_pnl_inr`, before
  charges).
- **Storage.** Each book is one SQLite file, `data/shadow/<NAME>.db`:
  - `tracked_advisories` holds its trades;
  - `shadow_signals` holds every signal and its fate: `OPENED`, `BLOCKED` (checklist),
    `GATE` (risk gate or send cutoff) or `NO_PLAN` (no liquid legs). Each row has the spot,
    DTE, ATM IV and daily trend. `same_as_live` marks trades the live book also held.
- **Failures** are logged (`Shadow ... failed`) and never stop the live cycle.

## Books (config/settings.yaml, `runtime.shadow_books`)

| Book | What it is | Question it answers |
|---|---|---|
| SWING_TREND, MONTHLY_CONDOR, PANIC_PUT, MONTHLY_PUT | The sleeves cut on 2026-12-02 | Do they make money forward, with live quotes? |
| SC_BEAR_CALLS | SWING_CREDIT plus bear call spreads in downtrends | Do the extra bear calls lose, as in 2010-26? |
| SC_DTE_1_7 | SWING_CREDIT at 1-7 days to expiry (live: 2-5) | Do the extra DTE 1 / 6-7 trades pay? |
| SC_NO_IV_FLOOR | SWING_CREDIT with no IV floor (live: IV >= 11) | Do the extra low-IV trades pay? |
| SC_SENSEX | Live SWING_CREDIT on SENSEX (BSE weekly, Thursday expiry) | Is the backtest loss real, or BSE end-of-day data quality? |
| FS_SENSEX | Live FAR_STRANGLE on SENSEX, 1 lot, entry 2 sessions before the Thursday expiry | Are far-OTM SENSEX weeklies overpriced like NIFTY's? SENSEX bhavcopy is too poor to backtest it |
| FS_NIFTY | FAR_STRANGLE on NIFTY, 1 lot, as it ran live on 2026-12-05 (taken off the live book that day) | Does the far-OTM premium pay forward once gap weeks are counted? The fixed backtest says about zero (docs/strategy-review-audit-2026-12-05.md) |
| SC_FINNIFTY | Live SWING_CREDIT on FINNIFTY (monthly), leg spread cap 2.5% (`max_spread_pct`; live 1.5%) | Does round 3's weak FINNIFTY pass hold on live quotes? |
| EXPIRY_STRADDLE | NIFTY expiry day: sell the ATM straddle at 09:20, 30% stop per leg, out by 15:15 | Does the weak 1-minute result (docs/strategy-review-intraday-2026-12-05.md) hold on real bid/ask? |

EXPIRY_STRADDLE needs a stop on each leg, which the live exit tracker does not model. So it
is not scored in the cycle: `shadow-report` scores it from the 5-minute recordings of each NIFTY
expiry day (`zero_dte_check.score_recorded_straddle`):
- sold at the bids of the first snapshot at or after 09:20;
- a leg whose ask reaches bid x 1.3 at a later snapshot is stopped at that level plus 2%, as a
  broker stop order would fill;
- otherwise each leg is bought back at its last ask by 15:15;
- gross of charges, about INR 100-150 per lot round trip.

The snapshot's own ask comes up to 5 minutes after the stop and overshoots: on 2026-12-01 it
doubled the loss compared with 1-minute data. The snapshots also miss short spikes, so stops are
undercounted.

The SC_* books also take every live bull-put trade. Judge them on the **Extra** columns of
the report, which count only trades the live book did not hold.

## Reading the results

On the VM:

```bash
cd /opt/ai-automator && .venv/bin/ai-automator shadow-report
```

- P&L is gross: the exit quote's bid/ask, before charges, as in live exit alerts. A NIFTY
  spread costs roughly INR 100-150 per lot in charges round trip.
- **Wait for about 40 trades or 6 months per book** before judging it, the same bar as the
  live book. At 85% win rates a handful of trades cannot tell an edge from none.
- Books without `symbols` score the live `rules_symbols` (NIFTY, BANKNIFTY) on the live
  cycle's cached data, with no extra API calls. A book with `symbols` (SC_SENSEX) fetches
  those underlyings itself after the live alerts are sent, and the recorder saves their
  candles and chains too (`data/recordings/live/<date>/`).
- SENSEX: Upstox serves it as `BSE_INDEX|SENSEX`; expiries, lot sizes (per expiry: 20 in
  Dec 2026, 25 from Jan 2027) and contract symbols come from `/v2/option/contract`, because
  BSE contracts are not in the NSE instrument master. The 2026-12-05 backtest of live
  SWING_CREDIT on SENSEX lost -8.5%/yr (60% wins vs 86% on NIFTY, Jul 2024 - Nov 2026);
  comparing this book and the recorded bid/ask with the BSE bhavcopy tells whether that loss
  is real.
- Not covered: days when the live cycle is paused (`/pause`) or blocked by an unresolved
  entry/exit, since the shadow books reuse that cycle's data.
- To add or change a book, edit `runtime.shadow_books` (strategy names from
  `strategies/playbook.py`, optional `params` overrides of `PlaybookParams`). Restart the
  service, and use a new name when the rules change, so old results stay comparable.
