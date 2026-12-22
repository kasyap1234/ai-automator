# Community strategies backtest, 2026-12-05

> **Code removed 2026-12-22** (rejected). To reproduce, check out commit 3915077.

Two strategies that experienced Indian options traders describe on TradingQnA and Reddit,
tested with the same engine, live parity and capital as the live book. **Neither passed.**
Both stay off. The live book is unchanged.

## What was tested

- **`MANAGED_CONDOR`**: the "45 DTE" routine from TradingQnA (tastytrade style).
  - Iron condor about 1 expected move out (about 16 delta) on the monthly expiry 35-60 days
    out, in every regime.
  - Take profit at 50% of the credit; exit at a loss of 2x the credit or at 21 days to expiry.
  - Weight 0.52, as MONTHLY_CONDOR.
  - Variants: put spread only; also stop when spot closes through a short strike.
- **`CALENDAR`**: long vega, the one common option trade that should earn when short premium
  loses.
  - Sell the at-the-money option on the monthly 21-40 days out; buy the same strike on the
    first monthly at least 21 days later.
  - Exit at +25% or -40% of the debit, or 7 days before the sold expiry.
  - Sized on the whole debit at weight 1.0.
  - Variants: only when IV <= 14; spot stop at 1 expected move from the strike.

Settings: NIFTY + BANKNIFTY, INR 4L, live parity, decision-print fills, 0.4% half-spread,
simple %/yr excluding idle-cash interest.

## Results (%/yr; MTM max drawdown in brackets)

"09:15 stops" is the engine default, used for the SWING_CREDIT baseline. "Close stops" judges
premium stops at 15:15 only. That is kinder to the new sleeves: their far-month legs are thin,
and single opening prints fire stops no live quote would.

| Strategy | 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| SWING_CREDIT (live), either stop mode | +0.5 (6.7%) | +11.5 / +11.9 (16.6%) | +6.8 (3.4%) | +6.2 (3.4%) |
| MANAGED_CONDOR, close stops | -0.7 (11.1%) | -1.9 (9.8%) | +2.9 (4.1%) | +0.7 (4.5%) |
| MANAGED_CONDOR, 09:15 stops | -1.3 (16.7%) | -3.9 (19.1%) | -1.4 (11.4%) | -2.7 (8.7%) |
| Managed put spread only, close stops | 0.0 (7.0%) | -0.7 (8.8%) | -1.0 (3.9%) | -1.6 (3.7%) |
| Managed + spot stop, close stops | -0.8 (11.9%) | -2.7 (12.3%) | +2.4 (3.9%) | -0.5 (4.3%) |
| CALENDAR, close stops | -1.6 (32.8%) | -10.4 (53.2%) | -10.7 (36.6%) | -9.2 (38.5%) |
| CALENDAR, 09:15 stops | -7.9 (81.5%) | -17.1 (77.7%) | -28.0 (68.2%) | -32.9 (67.3%) |
| CALENDAR IV <= 14, close stops | -1.0 (21.7%) | -2.3 (21.9%) | -8.0 (22.9%) | -6.1 (22.2%) |
| CALENDAR + 1 EM spot stop, close stops | +0.2 (20.9%) | -7.3 (49.6%) | -13.1 (34.8%) | -10.8 (31.2%) |

Win rates: managed condor 55-73%, calendar 37-58%, SWING_CREDIT 79-84%.

## Reading the numbers

- **MANAGED_CONDOR has no edge.** It loses in the development period (2010-19) and in the
  2020-24 confirmation in every variant. The only green cells are Jul24-Nov26 with close-only
  stops, a period already used for tuning other sleeves. It fails the project's bar of
  "positive in most years of the development period".
  - It repeats the 2026-12-02 finding for MONTHLY_CONDOR and MONTHLY_PUT: monthly premium
    selling on Indian indices has not paid after costs. The edge is in SWING_CREDIT's
    2-5-day weekly decay.
  - "1% a month on margin", as the community describes it, is not supported. The best
    realistic outcome here is about zero.
- **CALENDAR loses heavily in every period and variant.** A calendar is a bet that the index
  stays near the strike until the sold expiry. On a 21-40-day hold NIFTY and BANKNIFTY usually
  move more than that.
  - Nov24-Nov26: trades whose index move was under 1.5% won 92% of the time (+INR 4.5k on
    average). Moves of 1.5% or more, 19 of 31 trades, lost INR 7.5k on average.
  - The long-vega payoff it was meant to bring rarely showed up.
- No combined (SWING_CREDIT + sleeve) or 2x-spread runs were made: neither sleeve passed alone.

## Engine and data changes made for this test

- **Two-expiry structures** (`TradeIntent.structure="calendar"`, `long_expiry_dte`) and
  debit take-profit/stop rules (`debit_take_pct`, `debit_stop_pct`). The gate sizes a calendar
  on its whole debit. Its reward, for the R:R and charges checks, is its value at the sold
  expiry with spot at the strike, minus the debit.
- **`EngineConfig.open_premium_stops`** (default True, unchanged results): set it False to
  judge premium stops at the close only.
- **Relabelled contracts fix (`_relabelled_quote`).** NSE moved the expiry dates of listed
  contracts when the expiry weekday changed:
  - BANKNIFTY/FINNIFTY/MIDCPNIFTY monthlies on 2025-01-01 (for example 2025-01-29 became
    2025-01-30);
  - BANKNIFTY on 2025-08-01 (2025-09-25 became 2025-09-30).

  A position holding such a contract lost its quote and was marked at intrinsic value. One
  calendar booked -INR 71.6k on an INR 21k debit. The engine now finds the same strike and type
  within 5 days of the old expiry. SWING_CREDIT baselines are unchanged; monthly sleeves held
  across those dates were mispriced before.
- **Calendars are backtest-only** (`playbook.BACKTEST_ONLY`). The live advisory tracker assumes
  one expiry per trade, so config rejects CALENDAR in `rules_strategies` and in shadow books.
  MANAGED_CONDOR could run as a shadow book but has not earned one.
- **Far-month datasets.** `fo_daily.parquet` and `fo_daily_old.parquet` keep only the nearest
  3 expiries plus any within 45 days (`nse_bhavcopy._keep_expiries`). In the weekly era that
  leaves no NIFTY expiry beyond about 45 days. This test used NIFTY+BANKNIFTY rebuilds with
  expiries to 75 days: `fo_daily_far.parquet` and `fo_daily_old_far.parquet`, built by patching
  `_keep_expiries(max_dte=75)`, 37 s. SWING_CREDIT gives identical results on both.
