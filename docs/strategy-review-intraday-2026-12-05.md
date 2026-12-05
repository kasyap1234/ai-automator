# Intraday strategy search on 1-minute data, 2026-12-05

**Verdict: nothing to adopt.** Eleven intraday ideas were tested:
- three "whipsaw" ideas;
- eight popular retail strategies from Quantsapp, TradingWatch and backtest blogs.

None survives costs in both the development and confirmation periods.

## Data

The user's Upstox token serves (`data/intraday/nifty_1m/`, gitignored parquet):
- NIFTY index 1-minute candles from Jan 2022;
- expired NIFTY weekly options from Oct 2024: 114 expiries, strikes within 400 points of the
  expiry-day 09:15 index price, the 6 days before each expiry, trade prints only.

The scripts were run from the session scratchpad and are not in the repo. Rules were written
down before each run.

Periods:
- **Index tests:** develop 2022-23, confirm 2024-Nov 2026.
- **Option tests:** develop Oct24-Oct25, confirm Nov25-Dec26.

## Direction strategies on the index, gross points per trade

A futures round trip costs about 15 NIFTY points (STT 0.05% is about 13), so 15 is the pass
line.

| Strategy | Dev 2022-23 | Confirm 2024-26 | Trades/yr |
|---|---|---|---|
| Fade a move of 0.75 x ATR20 from the open (whipsaw idea 1) | +1.7 (t 0.4) | -13.0 (t -2.8) | 80-90 |
| Failed 30-min opening-range breakout, fade (whipsaw idea 2) | -1.3 | +1.8 | 160 |
| A. 15-min opening range breakout | +2.8 | +5.2 | 240 |
| B. 30-min opening range breakout | +4.8 | +7.2 | 235 |
| C. Previous-day high/low breakout | +2.9 | +4.2 | 195 |
| D. Supertrend (10,3), 5-min | +6.3 (t 2.5) | +5.7 (t 1.8) | 300-350 |
| E. EMA 9/21 cross, 5-min | +2.9 | +3.8 | 550 |
| F. Narrow-CPR breakout | -3.8 | +6.1 | 80 |

NIFTY shows mild intraday momentum: breakouts and trend signals earn 3-7 points, and fading
stretched moves lost in 2024-26. But every one is well under the cost of trading it.

B and D were also executed by buying the ATM weekly option, on real prints, INR per lot per year
after charges:

| Strategy | Dev Oct24-Oct25 | Confirm Nov25-Dec26 |
|---|---|---|
| B. ORB-30, buy ATM option | -68.9k | -18.8k |
| D. Supertrend, buy ATM option | -57.9k | -73.0k |

## Option selling on real prints, INR per lot per year after charges

Stress is a 1% worse entry with 3% stop slip.

| Strategy | Dev | Confirm | Stressed dev / confirm |
|---|---|---|---|
| 09:20 straddle SL30, re-enter after a stop, max 2 (whipsaw idea 3) | +13.9k | -0.1k | -190k / -221k (2%/5%) |
| Control: same with no re-entry, every day | +44.1k | +83.1k | -101k / -83k (2%/5%) |
| G. 09:20 straddle SL25, other leg's stop to cost | +7.6k | +57.6k | -63.7k / -28.3k |
| H. Straddle premium VWAP cross (about 1,700 trades a year) | -285k | -359k | worse |

**Non-expiry days of the control.** The entry-minute sweep from 09:17 to 09:25 is negative in the
development year at every minute except 09:20-09:21. It is about zero with a 1% entry penalty.
So it fails.

**Expiry days only (the 0DTE straddle SL30, exit 15:15).**
- Positive in both years for entries from 09:20 to 09:26.
- With a 1% entry penalty and 3% stop slip: +16-24k per lot in the development year and +11-19k
  in confirmation.
- But it is statistically weak: about INR 500 a day per lot, t = 1.3 per year (1.8 over both),
  falling to 1.0 / 0.8 under that stress. Without its 3 best days, the development year is about
  flat.
- The earlier "noise" reading in the 0DTE review was too strong. Consistent across entry minutes
  but not reliable is the fair description.
- It would need a naked-short exception and minute-level stops (broker stop orders).
- **Not adopted.** At most it is a shadow-book candidate.

## Reading

- Intraday edges in NIFTY are a few points, and costs are about 15 points a round trip (futures)
  or the bid-ask spread plus INR 40 brokerage per round trip (options).
- High-frequency rules (EMA cross, VWAP cross) lose the most because they pay costs most often.
- Kotak Neo's INR 10/order brokerage changes none of these verdicts.
