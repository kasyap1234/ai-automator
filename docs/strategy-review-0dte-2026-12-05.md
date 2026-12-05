# Intraday and overnight short straddles, 2026-12-05

The popular Indian "9:20 straddle" family, never tested here before:
- sell the ATM straddle (or a strangle) on the nearest expiry at the open;
- each short leg has its own stop-loss;
- buy back at the close.

**Result:** only the **expiry-day (0DTE) version** passes development and confirmation. It
depends heavily on fill quality, and it only works unhedged. Every other variant fails.

## Method

There is no engine run: `ai_automator.backtest.ohlc_straddle` uses bhavcopy OHLC from
`fo_daily_old.parquet` and `fo_daily.parquet`, NIFTY + BANKNIFTY.
To rerun: `uv run python -m ai_automator.backtest.ohlc_straddle [--haircut 0.02 --slip 0.05] [--only TEXT]`.

- **Per-leg stops can be judged from daily data.** A leg with a fixed stop and no re-entry is
  path-independent: it is stopped if its day high reaches entry x (1 + SL), otherwise it is
  closed at the close.
- **Entry:** the 09:15 open print of each leg. ATM is the strike where the CE and PE opens are
  closest (parity). The strangle puts its short strikes 0.5 or 1 x the straddle price beyond
  spot.
- **Fills:** 0.4% half-spread. Stop fills are at the stop + `SLIP`. `EH` is an extra haircut on
  the short entry, to stress the open print.
- **Costs:** the repo cost model (STT 0.15%) on every leg.
- **Return measure:** "return on margin" with naked margin = 12% of notional, one margin unit per
  trade, simple %/yr.
  - 4L carries one naked NIFTY lot (about INR 2L margin), so return on 4L is about half these
    figures.
  - Rupee figures for one lot are given below.

## Results (return on margin %/yr, base fills: haircut 0, stop slip 2%)

| Variant | 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| 0DTE straddle, no stop | +6.1 (DD 90%) | +41.5 (DD 36%) | +47.0 (DD 33%) | +34.2 (DD 33%) |
| 0DTE straddle SL30 | +14.3 (DD 10%, 8/10 yrs +) | +22.7 | +19.4 | +18.9 |
| 0DTE straddle SL50 | +18.1 (DD 12%, 9/10) | +38.8 | +24.1 | +18.2 |
| **0DTE strangle 0.5EM SL50** | +11.3 (DD 6%, 9/10) | +31.9 (DD 8%) | +22.0 (DD 5%) | +25.1 (DD 5%) |
| 0DTE strangle 1EM SL50 | +6.8 (DD 5%, 10/10) | +24.4 | +8.6 | +9.9 |
| 1DTE straddle SL30 | -2.0 | -3.8 | +9.3 | +22.6 |
| Every day straddle SL30 | -117 | +7.6 | -9.8 | -2.6 |
| Overnight straddle (sell close, buy next open) | -38.3 | -23.8 | -44.4 | -46.6 |
| Overnight into expiry day | -0.1 | -3.2 | +5.4 | +5.1 |

Before 2016 there were only monthly expiry days (12 a year per index). BANKNIFTY weeklies
start mid-2016 and NIFTY weeklies in 2019.

### Fill stress (0DTE)

| Variant | Fills | 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|---|
| Straddle SL30 | haircut 2%, slip 5% | +7.3 | +2.5 | +5.1 | +6.0 |
| Straddle SL50 | haircut 2%, slip 5% | +11.3 | +19.5 | +10.1 | +5.5 |
| **Strangle 0.5EM SL50** | haircut 2%, slip 5% | +8.5 | +22.2 | +15.4 | +19.3 |
| Straddle SL30 | haircut 5%, slip 10% | -3.9 | -29.6 | -17.8 | -14.4 |
| **Strangle 0.5EM SL50** | haircut 5%, slip 10% | +4.3 | +6.9 | +4.9 | +10.0 |

### One NIFTY lot, current rules (Nov24-Nov26, 108 expiry days)

Strangle 0.5EM SL50, about INR 2L margin:

| Fills | INR/yr | Worst trade | Max drawdown |
|---|---|---|---|
| Base | +49k | -6.6k | about 14k |
| Haircut 2%, slip 5% | +38k | -7.4k | about 16k |
| Haircut 5%, slip 10% | +21k | -8.7k | about 20k (both indices) |

BANKNIFTY monthly expiry days add little: +9k, +6k and -0.2k a year at the three fill levels.

## Checks

- **The open prints are not obviously fake.** Spot implied by the option opens agrees with the
  futures open: median -1 bps, IQR -10 to +8 bps.
  - Trades whose prints agree within 5 bps earn the most (+0.61% of margin per trade).
  - Those more than 40 bps off earn the least (+0.10%).
  - So the edge does not come from bad prints.
- **Not concentrated.** The top 5 trades are 12% of total profit.
  - Positive in 15 of 17 years for both the straddle SL30 and strangle 0.5EM SL50.
  - The weak years are 2023-24.
- **Hedging kills it.** Buying wings at 2 or 3 EM for defined risk (strangle 0.5EM SL50, stress
  fills) cuts the edge from +3.6 to +5.0 bps/trade to about -1.3 to +1.7.
  - NIFTY now: INR 10-16k/yr per lot instead of 38k.
  - The edge needs naked short options, which the risk gate does not allow today.

## Caveats

- **The entry price is the first trade of the day.** No one is guaranteed that fill. The real
  9:20 entry happens after the most volatile five minutes, and its sign versus the open print
  is unknown. The edge at a 5% haircut is thin.
- **Fast markets.** On 0DTE, stop fills in a spike can slip more than 10%.
- **Undefined risk.** Gap-like intraday moves are limited only by stops executing; the worst
  2020-24 day was -122 bps of notional (about -INR 20k per NIFTY lot today).
- **Concentrated short gamma.** It stacks short gamma on the same NIFTY expiry days that
  SWING_CREDIT is exposed to.
- **Intraday, not swing.** The advisory bot is a swing tool. A naked intraday strategy with
  per-leg stops needs:
  - a gate exception for undefined risk;
  - entry alerts at about 09:20;
  - stops placed at the broker immediately, because an advisory alert is too slow.

## Verdict

This is the first new strategy that passes the development period. It is not adoptable on
backtest evidence alone, because the edge is about the same size as the fill uncertainty.

The next step is to measure real 09:15-09:25 quotes on expiry days before building anything
live.

## Expiry-day check (set up 2026-12-05)

The live daemon already records full NIFTY/BANKNIFTY chains (and SENSEX from 2026-12-05) with
bid/ask every 5 minutes, about 4 MB a day. The first snapshot after the open lands at about
09:15:50 and the next at about 09:21.

Run `deploy/zero-dte-check.sh` locally after the close, weekly or whenever convenient. It:
1. copies finished `option_chains.parquet` days from the VM to `data/recordings/vm/`;
2. updates the bhavcopy;
3. runs `python -m ai_automator.backtest.zero_dte_check`;
4. writes `data/zero_dte_check/<date>.txt/.csv`.

For each expiry day it compares the strangle 0.5EM SL50 and straddle SL30 picks:
- open prints vs the recorded bid at the first snapshot (`entry_gap_pct`; `--entry 09:20` for
  the classic entry time);
- high-based stops vs recorded asks crossing the stop;
- backtest vs recorded P&L per lot.

**Decision rule after about 10-12 NIFTY expiry days:**
- median entry gap at or below about 2% and recorded P&L tracking the backtest: build it,
  starting with a shadow book;
- gap of 5% or more: drop it.

Recorded stops use 5-minute snapshots, so they miss short spikes that the day high catches.

## 1-minute re-test on real option prints (2026-12-05): fail

The user's Upstox token serves 1-minute candles for expired NIFTY weekly options from Oct 2024
(114 expiries; trade prints, no bid/ask) and for the NIFTY index from Jan 2022. All 113 expiry
days with data (Oct 2024 to Dec 2026) were downloaded, covering strikes within 400 points of the
09:15 index price.

Pre-registered before any result:
- the two checked variants (strangle 0.5EM SL50, straddle SL30);
- entry at the close of the 09:20 candle as primary, with 09:15 and 09:30 for comparison;
- per-leg stop on the first later candle whose high crosses entry x (1+SL), filled at the worse
  of the level and that candle's open, plus slip;
- otherwise buy back at the 15:20 close;
- 0.4% half-spread, INR 20/order;
- develop Oct24-Oct25, confirm Nov25-Dec26.

INR per lot per year, base fills (2% entry haircut / 5% stop slip in brackets):

| Variant, entry | Dev Oct24-Oct25 | Confirm Nov25-Dec26 |
|---|---|---|
| Strangle 0.5EM SL50, 09:20 (primary) | +25.0k (+16.5k) | +1.8k (-7.8k) |
| Strangle, 09:15 | +30.4k (+21.6k) | +21.8k (+12.0k) |
| Straddle SL30, 09:20 | +31.5k (+14.0k) | +25.5k (+3.6k) |
| Straddle, 09:15 | +37.8k (+19.2k) | +16.7k (-6.2k) |
| Bhavcopy open-print backtest, strangle (same days) | +37.3k | +58.0k |
| Bhavcopy open-print backtest, straddle (same days) | +4.5k | +70.0k |

Entry-minute sweep, 09:15 to 09:30:
- **Strangle:** positive at every minute in the development year. In the confirmation year it
  is positive only for entries at 09:15-09:17, and about zero or negative from 09:19, or from
  09:18 under stress. The edge has shrunk to the first two or three minutes after the open,
  where prints are least fillable.
- **Straddle:** jumps from minute to minute (confirmation year: -23.8k at 09:16, +25.5k at
  09:20, -18.4k at 09:29), so it is noise.

**Verdict: do not build it.**
- The primary variant failed confirmation.
- The open-print backtest overstated the recent year by 2-4x on the same days.
- What remains is a first-minutes effect that neither manual nor automated orders can rely on.

The expiry-day check above can keep running, but no longer gates a decision.

The scripts (downloader, test and minute sweep) were run from the session scratchpad and are
not in the repo. Data is in `data/intraday/nifty_1m/` (gitignored parquet).
