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
