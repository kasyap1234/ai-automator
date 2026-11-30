# Strategy review, 2026-11-30

The question: which strategies in the positional book survive costs, slippage, margin and
manual execution for a retail trader with INR 4L in NSE index options?

## Bottom line

1. **Backtest bug fixed (daily market).** NSE bhavcopy repeats an untraded option's last
   traded close unchanged. That held for 99.9% of untraded rows in 2010-24, and 61% of all
   option rows are untraded. An untraded option also has no open print. The daily market marked
   the quiet wing of a held spread at that stale price (or at the last cached quote at 09:15).
   As a result, a spread could "lose" up to 3x its defined max loss: the MIDCPNIFTY condor of
   2025-07-28 shows -34.4k against an 11.5k cap. Stale long wings that never decayed also
   inflated condor profits. Untraded contracts are now re-priced with Black-Scholes at the
   snapshot spot, using IV interpolated from that expiry's traded OTM strikes. They are still
   never picked for new entries. This fix lowers the 2010-19 baseline from 5.3% to 4.5% a year,
   and nearly all of the drop is MONTHLY_CONDOR (+52k becomes +22k).
2. **One default changed: `sc_bear_side = False`.** SWING_CREDIT no longer sells bear call
   spreads in daily downtrends. Those spreads lost money in both periods: -4k on 41 trades in
   2010-19 and -108k on 315 trades in 2020-26. Without them, 2020-Nov 2026 goes from 21.8%/yr
   (DD 19.5%) to 29.0%/yr (DD 14.8%), and 2010-19 from 4.5% to 4.8%/yr at the same DD.
3. **New strategy MONTHLY_PUT passes the full protocol. It stays off until you enable it.**
   In the TREND_UP regime it sells a monthly bull put spread about one expected move below
   spot, managed exactly like MONTHLY_CONDOR. On 2010-19 it made +89k (PF 3.27, 1 losing year
   of 10). The 2020-26 confirmation made +98k (PF 3.79, 0 losing years of 7). Weekly P&L
   correlation with the rest of the book is about 0.0, and it did not raise the max DD.
   Recommendation: enable at weight 0.52. Caveat: it is another short-put sleeve (see risks).
4. **Nothing else earned a place.** The fast-selloff idea (CRASH_PUT) lost money in 7 of 10
   years. Term-structure IV, a variance-risk-premium gate, long-only SWING_TREND and dropping
   MONTHLY_CONDOR all failed either the 2010-19 test or the 2020-26 confirmation.

All runs: INR 4L, `min_one_lot_max_risk_pct = 0` (per the coordinator), no crash cap
(`max_crash_loss_pct` 0), 4 indices (only NIFTY and BANKNIFTY exist before 2021), fills at the
bhavcopy close, index half-spread 0.4% (0.8% in the "2x spread" column), simple returns on
INR 4L. Every table uses the fixed pricing unless the row says "old stale pricing".

## Test protocol and variant count

- I developed and tuned only on 2010-2019, then ran one confirmation on 2020-Jul 2024 plus
  Jul 2024-Nov 2026. Nothing was tuned on 2020-26.
- I tried 10 distinct 2010-19 variants, each with round parameters fixed before the run:
  term-structure IV, VRP gate (IV >= HV20), SWING_CREDIT without bear calls, SWING_TREND
  long-only, long-only + no-bear-call, MONTHLY_PUT, CRASH_PUT, the book without
  MONTHLY_CONDOR, the book without MONTHLY_CONDOR plus long-only + no-bear-call, and
  long-only + no-bear-call + MONTHLY_PUT. One extra run was void: I first named the
  monthly put strategy `TREND_PUT`, and checklist C3 (OI wall) applies to every strategy whose
  name starts with "TREND", so it blocked 865 entries. I renamed it MONTHLY_PUT and reran.
- 2x-spread runs: baseline, no-bear-call, long-only + no-bear-call, MONTHLY_PUT and the
  combinations.
- Confirmation runs (one each, never iterated): baseline, no-bear-call, long-only,
  long-only + no-bear-call, +MONTHLY_PUT, no-bear-call + MONTHLY_PUT, and
  long-only + no-bear-call + MONTHLY_PUT.

## Results

**Dev 2010-2019** (NIFTY, BANKNIFTY)

| Config | Trades | Net | Ann % | Max DD | Worst day | Losing yrs | 2x spread net / ann |
|---|---|---|---|---|---|---|---|
| A. Current book, old stale pricing | 490 | 211k | 5.3% | 11.1% | -26.8k | 2/10 | - |
| B. Current book, pricing fix (new baseline) | 485 | 179k | 4.5% | 11.1% | -26.8k | 3/10 | 146k / 3.6% |
| **C. B + SWING_CREDIT no bear call (ADOPTED)** | 446 | 191k | 4.8% | 11.1% | -26.8k | 3/10 | 159k / 4.0% |
| D. B + SWING_TREND long-only | 431 | 212k | 5.3% | 8.2% | -26.8k | 2/10 | - |
| E. C + D | 391 | 226k | 5.7% | 8.2% | -26.8k | 2/10 | 202k / 5.1% |
| F. B + MONTHLY_PUT | 579 | 284k | 7.1% | 11.1% | -26.8k | 3/10 | 238k / 5.9% |
| **G. C + MONTHLY_PUT (RECOMMENDED)** | 540 | 296k | 7.4% | 11.1% | -26.8k | 2/10 | 251k / 6.3% |
| H. E + MONTHLY_PUT | 487 | 324k | 8.1% | 8.2% | -26.8k | 1/10 | 287k / 7.2% |
| x. B + term-structure IV | 499 | 158k | 4.0% | 11.1% | -26.8k | 3/10 | - |
| x. B + VRP gate IV >= HV20 | 433 | 158k | 4.0% | 11.2% | -26.8k | 3/10 | - |
| x. B + CRASH_PUT | 507 | 142k | 3.5% | 13.8% | -26.8k | 3/10 | - |
| x. B without MONTHLY_CONDOR | 335 | 158k | 4.0% | 11.2% | -26.8k | 3/10 | - |

Rule-off baseline on the old pricing (row A) matches the coordinator's corrected figures:
5.3-5.4%/yr, DD 11.1%, 2 losing years. Per strategy, SWING_TREND made 134 trades and +80.6k.

**Confirmation 2020-Nov 2026** (4 indices). This is the only out-of-sample run. Configs
D, E and H did not pass the dev stage cleanly; they are shown for completeness.

| Config | Trades | Net | Ann % | Max DD | Worst day | Losing yrs | 2x spread net / ann |
|---|---|---|---|---|---|---|---|
| B. Current book, pricing fix | 1134 | 602k | 21.8% | 19.5% | -29.1k | 1/7 | 544k / 19.7% |
| **C. no bear call (ADOPTED)** | 866 | 801k | 29.0% | 14.8% | -26.2k | 0/7 | 722k / 26.1% |
| D. long-only | 1114 | 571k | 20.7% | 20.0% | -29.1k | 0/7 | - |
| E. C + D | 830 | 776k | 28.1% | 13.6% | -26.2k | 0/7 | - |
| F. B + MONTHLY_PUT | 1220 | 712k | 25.8% | 19.0% | -29.1k | 0/7 | - |
| **G. C + MONTHLY_PUT (RECOMMENDED)** | 956 | 899k | 32.5% | 14.8% | -26.2k | 0/7 | 807k / 29.2% |
| H. E + MONTHLY_PUT | 921 | 875k | 31.7% | 13.6% | -26.2k | 0/7 | 781k / 28.3% |

Split of the confirmation:

| Config | 2020-Jul 2024 ann / DD | Jul 2024-Nov 2026 ann / DD |
|---|---|---|
| A. old stale pricing | - | 24.1% / 10.9% (worst day -34.4k) |
| B. baseline (fixed pricing) | 19.2% / 19.5% | 26.7% / 10.9% |
| C. no bear call | 30.1% / 11.0% | 27.0% / **14.8%** |
| G. C + MONTHLY_PUT | 34.6% / 11.0% | 28.8% / 14.8% |

The honest negative: in the most recent 2.4 years, dropping the bear calls left returns about
flat and raised max DD from 10.9% to 14.8%. All of the gain came from 2020-24, where the bear
calls lost heavily (2022 alone went from -5.7k to +58.5k). The change passes the protocol on
the full confirmation, but it is not a free lunch for the current tape.

**Per-strategy, adopted book + MONTHLY_PUT (config G)**

| Strategy | Dev trades / net / PF / losing yrs | Confirm trades / net / PF / losing yrs | Confirm charges |
|---|---|---|---|
| SWING_CREDIT | 89 / +49.8k / 1.69 / 1 of 10 | 512 / +421k / 1.91 / 0 of 7 | 62.5k |
| SWING_TREND | 132 / +89.9k / 1.48 / 3 of 10 | 68 / +83.4k / 1.78 / 2 of 7 | 10.1k |
| MONTHLY_CONDOR | 157 / +20.3k / 1.15 / 4 of 10 | 208 / +225k / 2.14 / 2 of 7 | 46.5k |
| PANIC_PUT | 63 / +47.0k / 1.81 / 1 of 10 | 73 / +71.5k / 1.85 / 1 of 7 | 9.0k |
| MONTHLY_PUT (new) | 99 / +89.2k / 3.27 / 1 of 10 | 95 / +97.8k / 3.79 / 0 of 7 | 10.6k |

Weekly P&L correlation of each strategy with the rest of the book is between -0.12 and 0.06
in both periods. A strong caveat: P&L is booked on exit days, so this measure understates how
much short-put positions move together while they are open. Do not read 0.0 as "diversified".

## Per-strategy verdicts (sceptical retail view)

### SWING_CREDIT (weekly 2-5 DTE credit spread or condor, 0.8 expected move out)
- **Edge:** variance risk premium plus last-week theta, held overnight. This is real and is
  the book's engine since weekly expiries arrived. It made 4x more trades after 2019.
- **By hand:** a 2-leg NIFTY weekly put spread near the close is easy. The 4-leg condor is
  doable. Since Nov 2024 only NIFTY has weeklies on NSE, so BANKNIFTY, FINNIFTY and
  MIDCPNIFTY only reach DTE 2-5 in their monthly expiry week.
- **Liquidity:** fine on NIFTY. On FINNIFTY and MIDCPNIFTY, 75-83% of option rows don't trade
  on a given day, so a 0.4% half-spread is optimistic there.
- **Gap and expiry risk:** this is a short-gamma overnight hold. The stop is judged only at
  the open and the close, so an intraday spike is invisible to the backtest. Exiting at the
  open on expiry day is right.
- **Cost drag:** 62k of charges on 421k net in 2020-26. Acceptable.
- **Changed:** no bear call spreads (`sc_bear_side = False`). After 2010, Indian index
  downtrends snapped back too often: the bear side lost in both periods while the put and
  condor sides made all the money. The same evidence sank BEAR_CALL earlier.
- **Lead, untested:** in 2010-19 the VRP gate (IV >= HV20) lifted SWING_CREDIT alone from
  +29k to +45k (PF 1.23 to 1.55). The pre-registered test applied the gate to SWING_CREDIT and
  MONTHLY_CONDOR together, and the condor half failed. Applying it to SWING_CREDIT alone would
  be a cherry-pick of that result, so it is not adopted.

### SWING_TREND (20-day breakout, call or put debit spread, 10+ DTE, 3R target)
- **Edge:** time-series momentum. Upside breakouts carried it in both periods (+120k in dev).
- **By hand:** easy: two legs, a 10+ DTE expiry, stop judged on the close.
- **Downside breaks:** in 2010-19 they lost in 8 of 10 years (-38.8k), and in the book's 10
  worst weeks they added only +4.6k. In 2020-26 they made +34.9k (the 2020 crash and 2022).
  Long-only therefore passed dev but **failed confirmation** on its own (2020-26 20.7% vs
  21.8%/yr, DD 20.0% vs 19.5%). Unchanged; keep the bear side. It is the only sleeve that has
  paid in a real crash.
- **Sizing note:** at INR 4L, about a third of its signals are skipped for lack of risk
  budget. The lot sizes, not the weights, decide what gets taken.

### MONTHLY_CONDOR (RANGE regime, 25-45 DTE, about 1 expected move out)
- **Edge:** monthly theta in quiet tapes.
- **After the pricing fix it is the weakest sleeve in dev:** PF 1.15, 4 losing years of 10,
  +8.8k with 2x spreads, and 33k of charges against 20k net. Most of its old 2010-19 profit
  came from stale long wings that were never marked down. In 2020-26 it is strong
  (+225k, PF 2.14).
- **By hand:** a 4-leg monthly condor is fine on NIFTY and BANKNIFTY. On MIDCPNIFTY and
  FINNIFTY the far wings are often untraded and the quotes are wide. That is exactly where the
  stale-price artifact lived.
- **Verdict:** keep, because removing it cut returns in dev (4.5% to 4.0%/yr) at the same DD.
  It is marginal before 2020. I would trade it only on NIFTY and BANKNIFTY for liquidity. That
  restriction is an untested liquidity judgement, not a backtest result.

### PANIC_PUT (HIGH_VOL regime, below SMA50, green day: put credit spread)
- **Edge:** selling fear after the first bounce. It has the best risk-adjusted record:
  PF 1.8, 1 losing year in each period.
- **By hand:** two legs, at elevated IV, so quotes are wide. Use limit orders near mid.
- **Risk:** it owns the worst day: -26.8k on 2011-01-06, a 6-lot BANKNIFTY spread. Checklist
  C2 is its crash brake; keep it (exempting C2 was already rejected).
- **Term-structure IV** (pricing strikes off the traded expiry's IV) made it worse: 34k vs
  46k in dev. In a panic, front-week IV is higher than the target expiry's, so the current
  code accidentally places the short put further out. That accident helps. Left as is.

### MONTHLY_PUT (new, off by default; recommend enabling at weight 0.52)
- **Rule:** in the TREND_UP regime (ER20 >= 0.3, spot above SMA50, HV not in the top fifth),
  at 14:30-15:20 sell a bull put spread on the 25-45 DTE expiry. The short strike is 1.0
  expected move below spot, the wing 0.25 EM (at least 4 strikes). Take profit at 50% of
  credit, stop at 2x credit or a close below the short strike, exit 7 DTE before expiry, hold
  at most 20 days. This reuses the MONTHLY_CONDOR builder unchanged, so no new parameters
  were fitted.
- **Why it is plausible:** index put-writing in uptrends is the most documented premium edge.
  It fills the only regime the monthly sleeves did not cover.
- **Evidence:**
  - Dev: 99 trades, +89k, PF 3.27, lost only in 2013 (-0.6k).
  - 2x spreads: +75k.
  - Confirmation: 95 trades, +98k, PF 3.79, 0 of 7 losing years.
  - The book's max DD did not rise in either period.
  - Dev P&L is lumpy: BANKNIFTY made 83k of the 89k, and 2014 made 46k. In 2020-26 it was
    spread across all four indices (NIFTY 42k, BANKNIFTY 33k).
- **Risks:** it is short puts. A crash starting from a calm uptrend (Feb 2020 style) hits it
  together with SWING_CREDIT's put spreads and PANIC_PUT. The portfolio crash cap being built
  in the risk gate is the right place to bound that. Enable it only with that cap in place.

## Rejected (10 variants on 2010-19)

| Idea | Why it was tried | Result | Verdict |
|---|---|---|---|
| CRASH_PUT: HIGH_VOL, below SMA50, fresh 20d low, red day, bear put debit spread | Make money in fast selloffs | 22 trades, -35.9k, PF 0.24, lost 7 of 10 years, earned 0 in the book's worst weeks. Raised DD 11.1% to 13.8% | Rejected. Indian selloffs bounce, and buying puts after the fall buys expensive IV at the low. Code kept, off |
| Term-structure IV for regime credit | Strikes should use the traded expiry's IV | 4.5% to 4.0%/yr; PANIC_PUT 46k to 34k | Rejected (`rp_term_iv` off). `MarketContext.iv_for` kept for future use |
| VRP gate (IV >= HV20) on SWING_CREDIT + MONTHLY_CONDOR | Sell premium only when it is rich | 4.0%/yr; condor turned negative | Rejected (`vrp_min_ratio` None). SWING_CREDIT-only is a lead, not adopted |
| SWING_TREND long-only | Downside breaks lost 2010-19 | Dev 5.3%/yr, DD 8.2%; failed confirmation (20.7% vs 21.8%, DD 20.0%) | Rejected (`st_long_only` off) |
| Drop MONTHLY_CONDOR | Weak after the pricing fix | Dev 4.0%/yr vs 4.5% | Rejected; condor still adds |

Not re-tried (rejected before with evidence, and I had no new angle): BEAR_CALL,
regime-gated SWING_TREND, breakout ensemble, trailing stop, event filter, SENSEX, F&O stocks,
SWING_REVERSION, GAP_FADE, RANGE_CONDOR, 5% minimum credit, PANIC_PUT C2 exemption, intraday
strategies.

## Ranked recommendations

1. **Keep the pricing fix and trust only fixed-pricing numbers.** Earlier condor results,
   especially before 2020 and on MIDCPNIFTY and FINNIFTY, were flattered by stale wings.
2. **Ship `sc_bear_side = False` (done).** It gives +7 points a year and -4.7 points of DD on
   2020-26 overall. Watch the recent period, where it raised DD (10.9% to 14.8%).
3. **Enable MONTHLY_PUT at weight 0.52**, ideally after the crash cap lands. Config G
   confirmation: 32.5%/yr, DD 14.8%, 0 losing years; 29.2%/yr with 2x spreads.
   2010-19: 7.4%/yr, DD 11.1%. Live needs `MONTHLY_PUT` in `runtime.rules_strategies`.
   `live_engine` already fetches the 25+ DTE expiry it uses.
4. **Restrict the 4-leg monthly condor to NIFTY and BANKNIFTY** for execution quality.
   This is not backtest-proven.
5. **Do not add a crash-hedge strategy.** The only sleeve that paid in a real crash is
   SWING_TREND's bear side, at a long-run cost (-39k in 2010-19). Bound gap risk with the
   portfolio crash cap rather than with a strategy.

## Other findings

- **Checklist C3 trap.** C3 (OI wall) checks `strategy.startswith("TREND")`, so any new
  strategy named TREND_* is silently vetoed. Worth changing C3 to an explicit set when
  `playbook.py` is next refactored.
- **Gate rejections dominate.** Many SWING_CREDIT and MONTHLY_CONDOR signals are rejected by
  `min_credit_risk_reward = 0.10`: a 0.8-1.0 EM short with a 4-strike wing often collects less
  than 10% of the width. That is config, out of scope here.
- **Backtest blind spots remain:** fills at the bhavcopy close, stops judged twice a day, and
  model prices for untraded wings with flat IV beyond the last traded strike. Flat IV
  under-prices far OTM put wings, which is mildly conservative for credit spreads.
- **Test count:** the worktree had 99 tests plus 1 skipped, not the 103 you mentioned
  (`main` probably has more). It now has 103 plus 1 skipped, all passing.

## What changed in code

- `backtest/daily_market.py`: Black-Scholes re-pricing of untraded contracts at both
  snapshots (`model_untraded=True` by default; `False` restores the old behaviour), vectorised
  BS and IV helpers, and ATM IV per expiry (up to 60 DTE) in the context.
- `strategies/features.py`: `MarketContext.expiry_ivs` and `iv_for()`, filled from the chain
  `iv` column in `build_context`.
- `strategies/playbook.py`:
  - **Default change:** `sc_bear_side=False`.
  - New switches, all off: `st_long_only`, `vrp_min_ratio`, `rp_term_iv`.
  - New strategies, both off: `MONTHLY_PUT` (book `premium_t`, weight 0.52) and `CRASH_PUT`
    (book `directional_c`, weight 0.25).
- `strategies/live_engine.py`: fetches the expiry at `tp_dte[0]` near the close.
- Tests: untraded re-pricing (unit and open snapshot), the new switches and strategies, and
  per-expiry IV in `build_context`.
