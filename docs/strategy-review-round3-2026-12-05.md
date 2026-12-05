# Strategy search, round 3, 2026-12-05

Three tracks ran in parallel:
- options ideas through the engine (agent);
- index-futures effects (agent);
- community research plus a far-OTM strangle test (done directly).

All used the usual protocol: develop on 2010-19, confirm once on 2020-Jul24 and Jul24-Nov26, and
report Nov24-Nov26 (current SEBI rules) separately.

## Baseline

SWING_CREDIT, live parity, INR 4L, %/yr (DD):

| 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|
| 0.5 (6.7%) | 11.5 (16.6%) | 6.8 (3.4%) | 6.2 (3.4%) |

## 1. Options ideas through the engine

| Idea | Result | Verdict |
|---|---|---|
| Ladder (2-3 SWING_CREDIT positions per index) | +9 to +12 trades; return/DD worse on dev and Jul24-Nov26. Entries are limited by the R:R floor and liquidity checks, not by concurrency | Fail |
| BANKNIFTY monthly in its expiry week | Already happens: the baseline has 13 BANKNIFTY trades in Nov24-Nov26 (+20k) | Nothing to do |
| SWING_CREDIT on FINNIFTY + MIDCPNIFTY | Combined book 16.7 / 9.7 / 7.5 %/yr (DD 8.4 / 3.4 / 3.4%), standalone 6.4 / 4.0 / 1.9; survives 2x spread with the same caps | Weak provisional pass (see caveats) |
| Call side only in RANGE regime | Passed dev 4/6 years; confirmation fell to 6.3 and 5.3 %/yr, DD up to 12% | Fail |
| Call side below SMA50, or after a rally | Failed dev | Fail |
| Event IV crush (iron fly into RBI/Budget/elections) | Lost in 7/10 dev years | Fail |
| Long straddle into events | Lost in 10/10 dev years | Fail |
| Skip DTE-3 entries (weekday diagnostic) | In-sample on dev, failed both confirmations | Fail |

Caveats on FIN/MIDCP:
- No data before 2021, so the development step was skipped.
- Only 13 standalone trades under current rules.
- MIDCPNIFTY lost in Nov24-Nov26.
- It only works with the strict leg filter at a 2.5% spread cap, and live checks 1.5% for every
  symbol.
- 2020-24's gain came mostly from MIDCPNIFTY weeklies, which no longer exist.

Code is default-off:
- `SWING_CREDIT_L2/L3` (backtest-only), `sc_call_when`, `sc_skip_dtes`;
- `EngineConfig.spread_cap_pct_by_symbol`;
- `tests/test_sc_research_params.py`.

Scripts and logs are in scratchpad `agentA/`.

## 2. Index futures

Costs include 0.05% STT on futures sells (Budget 2026) on all history, with 4L carrying about 1
NIFTY lot.

- **Overnight drift: fail.** The drift is real in 2010-19 (3.5 bp/night NIFTY, 6.4 bp BANKNIFTY)
  but below the ~8 bp round-trip cost, and gone since 2024.
- **Turn-of-month and pre-holiday: fail.** Positive in dev years but weak (t about 1.2-1.7), and
  reversed in Jul24-Nov26.
- **NIFTY/BANKNIFTY pairs: fail.** Negative or Sharpe about 0.1, and a 1+1 lot pair needs about
  INR 5.3L margin.
- **Momentum and rotation: fail.** Nothing beats buy-and-hold in dev, consistent with the earlier
  200-DMA result.
- **Buy after a sharp fall (3-day hold): inconclusive.**
  - About 6 trades a year, dev t = 1.3, and it turns negative without its top 5 trades.
  - The worst trade is -83% of 4L (March 2020).
  - It buys exactly when the put book is stressed.

Scripts and results are in scratchpad `agentB/` (`results_table.md`).

## 3. Community research (TradingQnA, Reddit, CNBC-TV18, Quantsapp)

- **PR Sundar** sells straddles, strangles and ratio spreads, trades smaller when VIX is high and
  stays out above 30.
  - He settled a SEBI case in May 2023 over unregistered investment advice: INR 6.07 crore
    disgorged and a one-year bar on dealing.
  - Quantsapp's 2025-26 NIFTY 1x2 call ratio spread lost INR 52k before costs.
- **Expiry-day strategies, Quantsapp (Oct 2025-Sep 2026, NIFTY):**
  - 9:20 straddle with stop-to-cost: INR 57k before costs, INR 8k after.
  - INR 1 far-OTM expiry selling: INR 6.3k before costs, INR 1.6k after.
  - Costs dominate intraday edges.
- **Experienced sellers on Reddit:**
  - They aim for about 2%/month at most.
  - Most pledge NIFTYBEES, mutual funds, T-bills or G-secs as margin.
  - One sells a naked weekly strangle at 5-6 delta on Friday with a 1% stop.
- **Akshat Shrivastava's view** is options layered on a core equity portfolio (mostly US); it is
  not an index-trading system.

## 4. Far-OTM naked weekly strangle (from the Reddit idea)

The method is a standalone daily-close script, `ai_automator.backtest.far_strangle`:
- Sell a CE and PE about 2x the ATM straddle beyond spot (about 5 delta) at the close, 2 trading
  days before the nearest expiry.
- Stop if cost to close is 3x the credit at a later close; otherwise settle at intrinsic on
  expiry.
- Fills: 0.4% half-spread, plus extra entry haircut and stop slip as stated.
- Return is on 12%-notional naked margin.

| Variant (entry haircut / stop slip) | 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| 2x straddle, 0% / 5% | +11.0 (DD 10%) | +19.9 (DD 30%) | +15.8 (DD 13%) | +17.5 (DD 9%) |
| 2x straddle, 2% / 10% | +10.4 | +18.0 (DD 33%) | +13.1 | +14.6 |
| 2x straddle, 5% / 10% | +9.7 | +16.2 (DD 34%) | +11.6 | +13.3 |
| Call side only (2% / 10%) | +1.8 | +9.5 | +9.9 | +9.1 |
| Put side only (2% / 10%) | +7.2 | +8.5 | +7.3 | +12.2 |
| 1.5x straddle, 2% / 10% | +14.8 | +28.7 (DD 52%) | +15.7 | +19.1 |
| Entry 4 days before expiry, 2x, stop 3x | +7.0 (DD 34%) | +19.1 | +2.6 | +6.5 |

Win rate is 90-94% and about 2-4% of trades are stopped.

**One NIFTY lot, Nov24-Nov26** (2x, 2% / 10%):
- INR 33k a year, worst trade -16k, max drawdown -21k.
- BANKNIFTY (monthly only now) lost INR 6k a year.

**Correlation with SWING_CREDIT** (weekly):
- About 0 in 2010-19 and Jul24-Nov26, and 0.29 in 2020-24.
- But SWING_CREDIT's worst week in 2020-24 (-28k) was also -23k here: the tails line up.

**Reading:** far-OTM short-dated NIFTY options look persistently overpriced, both calls and puts.
That fits two earlier findings:
- buying wings destroyed the 0DTE edge;
- retail option buyers lose about 90% of the time.

This is the strongest new candidate so far, but:
- **Naked risk.** The gate allows defined risk only. Stops are judged at daily closes only, and
  there is no stop on expiry day, so intraday and gap risk are only partly modelled (worst trade
  -22k per lot in March 2020 at 2020 lot sizes).
- **Entry prints.** Entries use close prints of cheap options; the 5% haircut stress still leaves
  +10-16%/yr on margin.
- **Overlap with the live book.** It overlaps SWING_CREDIT's entry window (DTE 2), so it adds
  short-gamma exposure on the same expiry weeks.

### Defined-risk version (long wings), NIFTY, one lot, INR/yr

| Wings | 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 | Worst trade now |
|---|---|---|---|---|---|
| None (naked) | +5.2k | +19.0k | +30.8k | +33.3k | -15.9k |
| At 4x straddle | +2.5k | +10.1k | +8.7k | +9.0k | -16.3k |
| At 6x straddle | +3.1k | +11.7k | +11.6k | +12.4k | -16.1k |

Wings at 3x straddle lose money.

- **Wings cost about 70% of the profit and don't cut the worst loss.** The losing weeks end just
  beyond the short strikes, where far wings pay nothing.
- **The hedged version fails the gate anyway.** Its R:R is 0.02-0.05 (median), and no trade
  reaches the gate's `min_credit_risk_reward` of 0.10.
- **So the edge is the naked version only.** Running it in the bot needs an undefined-risk
  exception in the risk gate.

### Engine backtest with live parity, and go-live (2026-12-05)

The user chose to run the naked version live. It is built as `FAR_STRANGLE`:
- NIFTY only, 1 lot (`fs_max_lots`);
- at the 15:15 decision 2 sessions before expiry, sell the CE and PE 1.6 expected moves out;
- close when the loss reaches 2x the credit (cost to close 3x), else at the expiry-day open,
  like every positional trade.

The risk gate accepts naked plans only for `risk.naked_strategies`. It sizes them on the
premium-stop loss and exempts them from the crash cap. The alert says the loss is not capped and
shows a 10% gap loss (about INR 1.6L per lot). Naked positions are left out of the crash book
that other entries are checked against.

Engine results, %/yr on INR 4L (MTM max drawdown):

| Book | 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| FAR_STRANGLE alone, NIFTY+BANKNIFTY history | +0.7 (3.1%), 120 trades, 9/10 yrs + | +1.4 (5.7%), 4/5 yrs | +4.9 (3.8%) | +5.8 (3.8%) |
| FAR_STRANGLE alone, NIFTY | 2 trades | +0.6 (1.3%) | +4.7 (3.8%) | +5.4 (3.8%), 68 trades, 87% win |
| SWING_CREDIT alone | +0.5 (6.7%) | +11.5 (16.6%) | +6.8 (3.4%) | +6.2 (3.4%) |
| SWING_CREDIT + FAR_STRANGLE (NIFTY) | +0.5 (6.5%) | +12.2 (16.5%) | +10.7 (3.8%) | +10.7 (3.8%) |

- **Correlation:** weekly P&L correlation with SWING_CREDIT is 0.00 (2020-24) and -0.21
  (Jul24-Nov26).
- **Liquidity:** the 1.5% leg spread check rejects the far call in about a third of weeks, and
  in nearly all weeks before 2020. Live will reject the same legs.
- **Doubled costs:** the same trades lose about INR 10-20 each.
- **Why the engine earns less than the standalone script** (INR 21k a year vs 33k per lot now):
  the expiry-day open exit and the spread check.
- **Remaining risk:** gap risk past the stop. A 10% gap would cost about INR 1.6L per lot.

## What next

1. **Far-OTM strangle.**
   - Re-test with very far wings (defined risk, so the gate allows it).
   - Then, if it holds, run it as a shadow book with real recorded quotes, alongside the 0DTE
     open-print check.
2. **FIN/MIDCP SWING_CREDIT.** A shadow book only, after a per-symbol live spread cap; FINNIFTY is
   the useful one.
3. **Collateral.** Pledging liquid funds or NIFTYBEES for margin remains the simplest, most widely
   used return booster.
