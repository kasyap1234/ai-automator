# Strategy review from an aggressive trader's seat, 2026-12-01

The question: what would a risk-taking, return-chasing retail trader change in the live
positional book (INR 4L; SWING_CREDIT without bear calls, SWING_TREND, MONTHLY_CONDOR,
PANIC_PUT, MONTHLY_PUT; 7% risk at weight 1; crash cap 20%)? Each idea was tested, not assumed.

## Bottom line

- **Adopted: let SWING_TREND winners run.** There is no fixed target now (it was 3R) and the
  maximum hold is 10 sessions (it was 5). It passed the 2010-19 dev period and every 2020-26
  confirmation cell.
- **Rejected:** the usual aggressive moves. Bigger size, tilting weight to the best sleeves,
  holding credit trades for 75% of the credit, a lower minimum credit and wider stops all
  lowered return per unit of drawdown. Size and tilt also deepened drawdown by 4-5 points.
- **Rejected after passing dev:** closer short strikes (weekly 0.6 EM, monthly 0.75 EM). They
  looked good on 2010-19 but failed the 2020-26 confirmation.
- **Not binding:** concurrency (5 → 10), the crash cap (20 → 30%) and the SWING_CREDIT IV floor.
  Results were identical, so these limits do not cost any return.

## Protocol

This follows `strategy-review-2026-11-30.md`:

- Variants were pre-registered with round values and first run on 2010-19 (NIFTY, BANKNIFTY).
- Only variants that beat the live book on 2010-19 went to confirmation. Each was confirmed
  once on 2020-Jul 2024 and Jul 2024-Nov 2026 (4 indices).
- Confirmation used both stop modes: close-only (the backtest default) and "anchored" intraday
  credit stops (closer to live).
- Settings: fixed pricing, 0.4% index half-spread, crash cap 20%, 1-lot rule off. All figures
  are simple %/yr on INR 4L, excluding idle-capital interest.

## Dev 2010-19, one change each (live book: 7.6%/yr, DD 11.1%, 2 losing years)

| Variant | %/yr | Max DD | Return/DD | Losing yrs | Verdict |
|---|---|---|---|---|---|
| Risk per trade 7 → 10% | 8.5 | 15.7 | 0.54 | 3 | worse |
| Concurrency 5 → 10 | 7.6 | 11.1 | 0.69 | 2 | not binding |
| Crash cap 20 → 30% | 7.6 | 11.1 | 0.69 | 2 | not binding |
| SWING_CREDIT shorts 0.8 → 0.6 EM | 8.4 | 11.5 | 0.73 | 1 | to confirm |
| Take profit 50 → 75% (credit) | 6.8 | 12.6 | 0.54 | 3 | worse |
| **SWING_TREND no target, 10-day hold** | **10.1** | **11.9** | **0.85** | **1** | **to confirm** |
| Weights: MONTHLY_PUT 1.0, SWING_TREND 0.5 | 9.6 | 16.5 | 0.58 | 3 | worse |
| Monthly shorts 1.0 → 0.75 EM | 9.5 | 11.3 | 0.84 | 1 | to confirm |
| No SWING_CREDIT IV floor | 7.6 | 11.1 | 0.69 | 2 | not binding |
| Stops 2x → 3x credit | 7.7 | 11.1 | 0.70 | 1 | noise |
| Min credit/width 10 → 5% | 8.2 | 14.8 | 0.56 | 3 | worse |

Dev combinations: all three passers together made 12.2%/yr (DD 11.9%, 0 losing years). At 10%
risk the same combination made 14.0%/yr, but DD rose to 14.6%.

## Confirmation (%/yr / max DD %)

| Variant | 2020-Jul24 close-only | 2020-Jul24 intraday stops | Jul24-Nov26 close-only | Jul24-Nov26 intraday stops |
|---|---|---|---|---|
| Live book | 33.9 / 10.9 | 30.6 / 8.8 | 27.0 / 13.3 | 31.4 / 8.8 |
| **SWING_TREND let run** | **41.5 / 10.9** | **38.4 / 8.0** | **29.1 / 8.8** | **32.3 / 8.0** |
| Monthly shorts 0.75 EM | 34.3 / 10.3 | 29.7 / 9.6 | 25.2 / 14.8 | 27.7 / 15.8 |
| SWING_CREDIT shorts 0.6 EM | 29.4 / 13.9 | 27.0 / 13.0 | 28.5 / 13.3 | 33.1 / 8.8 |
| All three | 39.1 / 13.0 | 35.2 / 12.8 | 27.1 / 15.1 (2024 lost) | 33.5 / 12.0 |
| All three at 10% risk | 35.1 / 16.6 | 29.3 / 16.9 (2024 lost) | 32.5 / 18.1 | 36.9 / 15.5 |

- **Let SWING_TREND run** is the only change that wins all four cells. Drawdown was the same or
  lower in each. SWING_TREND itself went from +62k to +206k in 2020-Jul24 (most of it in the
  2020 crash and recovery) and from +18k to +37k in Jul24-Nov26. With 2x spreads on 2010-19 it
  still beat the live book: 8.6 vs 6.4%/yr, DD 12.1 vs 11.7%.
- **Closer strikes** collect more credit and win more often, but their profit factor falls
  (SWING_CREDIT 1.99 → 1.51 in 2020-24). The extra credit is mostly payment for more gap risk.
- **Bigger size does not buy return here.** Lots are coarse on INR 4L, so a higher risk cap
  mostly admits signals that were too big before (SWING_TREND PF 1.46 → 1.21 on dev) and
  deepens the worst day (all three changes at 10%: -26k → -38k in 2020-24).

## What an aggressive trader should actually do

1. **Ship the SWING_TREND change** (done in code, not yet deployed). Breakouts are the book's
   only convex sleeve. Capping them at 3R cut off the fat right tail that pays for the losers.
2. **Compound instead of levering per trade.** When equity grows, raise
   `upstox.paper_cash_inr` (sizing capital), say quarterly. That keeps the tested 7% risk per
   trade and grows lot counts with the account. The tests show per-trade leverage beyond 7%
   gives up return per unit of drawdown.
3. **Leave the protective limits alone.** Checklist C2, the crash cap and concurrency cost
   nothing measurable. C2 was already shown to be what kept PANIC_PUT out of March 2020.

## Leads, not adopted

- PANIC_PUT at 0.75 EM inside the dev combination: DD fell 11.9 → 8.3% but return also fell,
  and it was not pre-registered on its own.
- Wider stops (3x credit) helped MONTHLY_PUT and hurt PANIC_PUT. The book-level result was noise.

## Live notes

- The live tracker already handles a SWING_TREND alert with no target. Exits are the
  15:15-close stop, the max hold and the session before expiry. The alert text now says
  "no fixed target".
- With 10-session holds, the known gap of counting NSE holidays as sessions matters slightly
  more: live may exit a day earlier than the backtest around holidays.
- SWING_TREND buys its spread on the ≥10 DTE expiry and flattens the session before expiry,
  so many 10-session holds end at that expiry exit.

## Rerun after the measurement fixes (2026-12-01, later the same day)

The tables above were measured before four corrections: daily mark-to-market (MTM) risk metrics,
an NSE session calendar for time exits, pricing for legs that leave the daily strike window
(a stale quote from another day made one March 2020 NIFTY 10500/10400 PE spread book
+INR 1.72 L on a 100-point width; most of the old 2020-24 SWING_TREND gain), and the live
entry controls in the backtest (`live_parity`). Same settings, INR 4L, close-only stops,
simple %/yr without idle interest. "old" = 3R target + 5 sessions, "new" = no target + 10.
Max DD and worst day are now from daily MTM equity.

| Period | Controls | old %/yr / DD / worst day | new %/yr / DD / worst day |
|---|---|---|---|
| 2010-19 | as before (no parity) | 7.1 / 12.9 / -24.7k | 9.9 / 12.7 / -24.7k |
| 2020-Jul24 | as before | 30.9 / 12.4 / -34.7k | 30.2 / 14.0 / -34.6k |
| Jul24-Nov26 | as before | 25.3 / 13.5 / -22.0k | 27.9 / 7.7 / -16.4k |
| 2010-19 | live parity | 0.5 / 7.4 / -11.2k | 0.4 / 8.9 / -11.2k |
| 2020-Jul24 | live parity | 24.5 / 7.8 / -19.0k | 23.1 / 7.8 / -19.0k |
| Jul24-Nov26 | live parity | 9.9 / 5.0 / -15.2k | 9.2 / 5.9 / -15.2k |
| Jul24-Nov26 | parity + next-open fill | 2.3 / 12.6 / -45.5k | 1.9 / 12.6 / -45.5k |
| Jul24-Nov26 | next-open fill only | 7.9 / 15.5 / -56.6k | 9.0 / 15.5 / -56.6k |

What this shows:

- **The SWING_TREND change is not a robust improvement.** Without the live controls it wins
  2010-19 and Jul24-Nov26 and roughly ties 2020-24 (the old 33.9 -> 41.5%/yr claim does not
  survive the stale-quote fix). With the live controls it is slightly worse in every period.
  The sleeve itself is small (13-19 trades per period under parity), so the sign of the
  difference is not reliable either way. It stays live because it was requested; the cost
  is longer overnight exposure and give-back of open profit, not larger initial risk.
- **The live entry controls cut the book roughly in half.** The selected-leg OI floor
  (`liquidity.min_atm_oi` = 50,000, applied to every leg including far wings since the
  safety fixes) rejects most MONTHLY_CONDOR and many MONTHLY_PUT/SWING_TREND entries.
  Removing only the OI floor restores about 28.6%/yr on Jul24-Nov26. Bhavcopy OI is end of
  day, not the 15:15 figure live sees, so the live effect is approximate. This floor is now
  enforced live; whether far wings need a separate, lower floor is an open decision.
- **Daily-data results are very sensitive to entry timing.** Filling at the next open instead
  of the decision print turns 25-28%/yr into 8-9%/yr (and 9-10 into ~2 with parity), with a
  -45k to -57k worst day. Next-open adds overnight gap risk live entries do not have, so it is a
  pessimistic bound; the decision-print fill is optimistic. Neither is a verified live return.
- Only forward results with confirmed fills (`/closed` P&L) and `compare-live` can settle
  which variant is better.

### Per-leg floor in lots (deployed 2026-12-01, `liquidity.min_leg_oi_lots: 100`)

The 50,000-unit OI floor was replaced on every selected leg by 100 lots of OI and 10 lots of
volume (the 1.5% bid/ask cap still applies to every leg). The reason is executability, not
returns: at the 2026-12-01 15:15 snapshot it let 85% of out-of-the-money BANKNIFTY monthly
legs within 8% of spot pass instead of 33%, while FINNIFTY wings stay rejected on spread.
Deployed configuration (new SWING_TREND, live parity, decision-print fill):

| Period | %/yr / MTM DD / worst day | Trades | With the 50k floor |
|---|---|---|---|
| 2010-19 | 2.8 / 5.1 / -11.2k | 276 | 0.4 / 8.9 / -11.2k |
| 2020-Jul24 | 22.9 / 7.1 / -19.0k | 505 | 23.1 / 7.8 / -19.0k |
| Jul24-Nov26 | 7.4 / 12.2 / -15.2k | 200 | 9.2 / 5.9 / -15.2k |

Mixed: better 2010-19, similar 2020-24, worse Jul24-Nov26 (MONTHLY_PUT -17k and SWING_TREND
-10k on the extra trades, drawdown doubled). Daily data models every traded contract with a
0.4% half-spread, so it cannot show which wings would really have filled; the floor was not
changed to chase these numbers.
