# Five-reviewer audit and the cut to SWING_CREDIT, 2026-12-02

Five independent reviewers each looked at one area:

- the premium-selling sleeves;
- SWING_TREND and portfolio construction;
- backtest correctness;
- the live decision path;
- the live runtime and exits.

They agreed on one point: the headline numbers in the earlier reviews (about 28%/yr in
Jul24-Nov26) were not what the live book could earn. This document covers the backtest
findings, the fixes, the new baseline and the decision. The live-bot fixes made the same day
are listed in the commit messages.

## Bottom line

- **The live book is now SWING_CREDIT only, on NIFTY and BANKNIFTY.**
  - SWING_CREDIT is the only sleeve with a measurable edge.
  - MONTHLY_CONDOR and MONTHLY_PUT show none.
  - PANIC_PUT's edge came mostly from a pricing artefact.
  - SWING_TREND's profit comes from a handful of trades. Its average trade is +0.03 to +0.08R
    under live parity, which is not distinguishable from zero.
  - FINNIFTY and MIDCPNIFTY legs almost never pass the live spread/OI checks.
- **Expected trading return under current rules (since Nov 2024): about 7%/yr, MTM drawdown
  about 3-4%.** This assumes decision-print fills and a 0.4% modelled half-spread. Filled at
  the next open, the same trades make 0.5%/yr with a 12.6% drawdown. Live fill quality at
  15:15-15:25 therefore decides whether the edge exists.
- **SWING_CREDIT alone is concentrated.** In 2020-Jul24 it made 11.5%/yr, but with a 16.6%
  drawdown. H1 2024 lost INR 46k, including the 2024-06-04 election-day stop.
- **Capital stays at INR 4L** until forward results (`/closed` P&L, `compare-live`) exist.
  The reviewers found that more capital mostly adds rupee exposure.

## What the backtest got wrong

1. **Premium take-profits at 09:15 fired on, and filled at, each option's bhavcopy OPEN.**
   - The open is a single first trade, often late and odd-lot. At the open, 20% of adjacent
     OTM put strikes have the higher strike cheaper than the lower one (no-arbitrage
     violated); at the close it is 6%.
   - Short legs exiting on an open TARGET printed a median 8% below the smile of the other
     opens.
   - Example: a BANKNIFTY 49400/49000 put spread booked +2.5k on the 2024-06-04 open prints.
     The legs closed that day about INR 25k against it.
2. **Any traded print was a valid fill.**
   - One FINNIFTY condor was sold for 192 on a 200-wide wing and booked +42.8k.
   - A FINNIFTY put spread was bought for 0.60 on a 100-wide spread and booked +23R.
   - Without parity, 11 trades whose profit exceeded their credit made 125k of the 267k
     Jul24-Nov26 total.
3. **The spread check never fired.**
   - Every traded contract is modelled at a 0.4% half-spread (0.8% wide), so the 1.5% cap
     only rejects legs under about INR 7.
   - Live sees FINNIFTY and MIDCPNIFTY wings at 4-7%. Only 2-3 of about 105 FINNIFTY OTM
     strikes passed live on 2026-12-01/02.
   - Doubling the modelled spread is a cliff, not a stress test: 0.8% per side is 1.6% wide,
     so every leg fails the 1.5% cap (one trade in two years). The 2x-spread runs below
     therefore raise the cap to 3%.
4. **Decisions use the 15:30 close, not 15:15.** UndrlygPric matches the last 5-minute close.
   The 15:15-to-close move is small (mean +0.075%) but nonzero.
5. **The confirmation window was used for tuning.** SWING_CREDIT's DTE 2-5, IV floor 11 and
   0.8 EM shorts, and SWING_TREND's break, d_trend and expiry rules were tuned on
   Jul24-Nov26 (see the playbook comments). That window is not out of sample.
   - About 60-80 variants were run across the reviews.
   - No untouched history remains; only forward data can validate changes now.

## Fixes (backtest)

- **`EngineConfig.open_premium_targets = False` (default).** Premium take-profits are judged
  at the 15:15 close only. These are unchanged at 09:15:
  - stops;
  - time exits;
  - the expiry-day flatten at the open.

  The live tracker still takes profit intraday on real bid/ask. Live therefore exits some
  winners earlier than the backtest does, which is conservative for the backtest.
- **`DailyMarket(filter_bad_prints=True)` (default).** A traded OTM or near-ATM print counts
  as untraded (model-priced, never picked for entry) when its IV is more than 35% + 2 vol
  points from the rolling median of the 5 nearest traded strikes of the same expiry/type, or
  when it breaks no-arbitrage.
  - The check covers both the close and the open print.
  - Deep-ITM rows are not judged: their IV is noise and they are never traded.
  - Cost: about 1,100-6,400 prints flagged per run; runtime is about 25-40% longer.
- **`_quotes_sane` in `build_plan_from_intent` (shared with live).** It rejects any of these
  plans:
  - a credit structure whose mid credit is ≥ 95% of the widest wing;
  - a credit structure with no credit;
  - a debit vertical whose debit is ≤ 5% of its width.
- **Symbols are decided in `runtime.rules_symbols` order**, as live does, not alphabetically.

Not fixed: the 15:30-vs-15:15 timing, the flat 0.4% half-spread, and 09:15 STOPs on open
prints. Open-print stops are biased pessimistic (+5%), so they work against the strategy.

## New baseline

Settings for every run:

- fixes on and live parity on;
- decision-print fill and close-only stops;
- INR 4L, 7% risk at weight 1, crash cap 20%;
- simple %/yr, excluding idle-cash interest.

2010-19 is NIFTY+BANKNIFTY only in both books (no other index data before then).

**Live book: SWING_CREDIT on NIFTY + BANKNIFTY**

| Period | %/yr | MTM max DD | Worst day | Trades | Win rate |
|---|---|---|---|---|---|
| 2010-19 | 0.5 | 6.7% | -11.2k | 57 (6/yr) | 79% |
| 2020-Jul24 | 11.5 | 16.6% | -29.7k | 280 (62/yr) | 79% |
| Jul24-Nov26 | 7.6 | 3.4% | -9.5k | 65 | 85% |
| Nov24-Nov26 (current rules) | 7.2 | 3.4% | -9.5k | 50 | 86% |

Stress runs. The spread runs compare at the same 3% cap; the 1x figure at a 3% cap is listed
first.

| Run | %/yr | MTM max DD | Worst day |
|---|---|---|---|
| Nov24-Nov26, 1x → 2x half-spread | 7.3 → 6.8 | 3.4 → 3.5% | -9.5k |
| 2020-Jul24, 1x → 2x half-spread | 10.7 → 9.3 | 17.8 → 19.2% | -30.0k |
| Nov24-Nov26, fill at next open | 0.5 | 12.6% | -45.5k |
| Nov24-Nov26, without the fixes | 7.4 | 3.4% | -9.5k |
| 2020-Jul24, without the fixes | 14.6 | 14.2% | -29.7k |

**Old book, for reference:** the five sleeves on four indices, with the same fixes.

| Period | %/yr | MTM max DD | Worst day | Trades | Before the fixes |
|---|---|---|---|---|---|
| 2010-19 | 1.6 | 8.5% | -17.7k | 268 | 2.8 / 5.1% |
| 2020-Jul24 | 15.0 | 8.4% | -19.0k | 486 | 22.9 / 7.1% |
| Jul24-Nov26 | 5.4 | 13.5% | -15.2k | 195 | 7.3 / 11.8% |
| Nov24-Nov26 | 5.4 | 8.9% | -11.5k | 161 | 7.4 / 8.1% |

Old book per sleeve under current rules, net INR over two years:

| Sleeve | Net INR |
|---|---|
| SWING_CREDIT | +56.5k |
| MONTHLY_CONDOR | +14.5k |
| PANIC_PUT | -2.4k |
| MONTHLY_PUT | -17.9k |
| SWING_TREND | -6.7k |

In 2010-19, SWING_TREND's +48k is the largest sleeve, but the trend reviewer found it rests on
a few trades.

## Reading the numbers

- **The fixes cost the old book about 2 points/yr in every period.** The backtest reviewer's
  larger estimate (−3 to −7) also re-priced 09:15 stops and time exits off a smoothed smile;
  this fix only removes the optimistic part.
- **SWING_CREDIT barely moves under current rules (7.4 → 7.2%/yr)**, because most of its
  recent take-profits happen at the close.
- **2020-24 was the weekly-expiry era**, with about 62 trades/yr on NIFTY+BANKNIFTY. Under
  current rules it is about 25/yr (BANKNIFTY monthly only).
- **The 2010-19 result (0.5%/yr) is a warning.** The sleeve is not reliably positive in a
  monthly-expiry market.
- **Running one sleeve on its own concentrates risk.** With no other sleeve competing for
  margin and the crash cap, SWING_CREDIT takes more lots: 7 lots on 2024-06-03 against 4 in
  the old book. Its 2020-24 drawdown (16.6%) is about twice the old book's. A same-day,
  same-direction entry limit across indices is untested.
- **The edge sits in the first overnight.** Next-open fills leave 0.5%/yr. The average edge is
  about 0.04 of max loss per trade, roughly 7 points on a 200-wide NIFTY spread. Track live
  fills against the bhavcopy close from the first trade.

## Decision

- **Live:** `runtime.rules_strategies: ["SWING_CREDIT"]`, `rules_symbols: ["NIFTY",
  "BANKNIFTY"]`, capital INR 4L.
- **Re-adding a sleeve** needs forward evidence, not another historical variant.
- **Review point:** after about 40 live trades or 6 months, compare `/closed` P&L and
  `compare-live` against the tables above. Stop the book if the realised edge per trade is at
  or below zero.

Reproduce with `run_playbook_backtest` on `DailyMarket(dataset, symbols=...)` (defaults now
include the fixes) and `EngineConfig(params=PlaybookParams(enabled=...))`, with
`runtime.rules_symbols` set to the symbols tested; `open_premium_targets=True` and
`filter_bad_prints=False` give the pre-fix behaviour.
