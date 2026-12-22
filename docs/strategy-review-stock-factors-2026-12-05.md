# Equity factors on NSE stock futures, 2026-12-05

> **Code removed 2026-12-22** (rejected). To reproduce, check out commit 3915077.

**Verdict: fail. Do not build.** Momentum, 5-day reversal and 52-week-high long/short books on NSE stock
futures earn at most +5%/yr on dev (2011-19) at 50% drawdown, turn negative on confirmation, and need
INR 10-25 lakh just to hold 5-15 names. Live `config/settings.yaml` is unchanged.

The one thing worth a footnote: a long-only top-quintile momentum book in cash equity beat the
equal-weight universe by 1.7-6.3 pts/yr in all four windows (section 5). That is a collateral-selection
idea for a separate sleeve, not an F&O strategy, and it is weaker evidence than it looks (section 6).

## 1. Data and method (`ai_automator.backtest.stock_factors`)

- **Panel:** every FUTSTK contract from the ~4,700 raw bhavcopies (old format 2010-01 to 2024-07-05, UDiFF
  to 2026-12-04): 2.27 M rows, 478 symbols, point in time, so stocks later dropped from F&O are in.
  `data/nse_bhavcopy/stk_fut_daily.parquet` (gitignored).
- **Lot size:** UDiFF has it. The old files do not, so it is derived from turnover / (contracts x OHLC/4)
  rounded with `_nice_lot`, then an 11-session rolling median. Checked on the UDiFF period against the true
  lot: 89.6% exact, 99.96% within 5%.
- **Continuous returns:** hold the near-month contract, roll at the close 3 sessions before expiry. Every
  daily return is same-contract (close(t-1) to open(t), open(t) to close(t)); the roll gap never enters.
- **Corporate actions:** a same-contract day with |move| > 20% is excluded when (a) the lot size moved >15%
  in the value-conserving direction, or (b) the price ratio is within 0.5% of 1/2, 1/3, 1/4, 1/5, 1/10, 1/20,
  1/50, 1/100, 2/3 (or inverses) and fewer than 10 names moved >10% that day. A looser fraction test (3%)
  was tried first and rejected: it deleted real crashes (23 Mar 2020, Adani Feb 2023, 4 Jun 2024 election
  day) because 0.75, 0.67 and 0.8 are plausible genuine closes.
  - **176 days excluded** (98 lot only, 75 lot + ratio, 3 ratio only). Spot checks that hit: ITC 2010-08-03
    (0.49), HDFCBANK 2011-07-14 (0.20), SBIN 2014-11-20 (0.10), INFY 2014-12-02 and 2015-06-15, RELIANCE
    2017-09-07 and 2024-10-28, TCS 2018-05-31, TATASTEEL 2022-07-28 (0.10), BAJFINANCE 2025-06-16 (0.10),
    HDFCBANK 2025-08-26.
  - **Remaining |daily return| > 20%: 289 of 760,693 (0.038%).** Mostly real crashes (2019 and 2020 hold
    118 of them). Some are demergers, which look like splits but have no lot change or clean ratio
    (VEDL 2026-04-30 0.35, ABFRL 2025-05-22 0.34, ADANIENT 2015-06-03 0.17). They stay in as losses.
- **Universe:** top 100 stock futures by trailing-20-session median turnover with >= 260 sessions of
  history. Stocks with futures that day at mid-year: 221 (2011), 135 (2014), 214 (2017), 141 (2020), 181
  (2024), 210 (2026). The 100-name universe is always full. Quintile = 20 names.
- **Strategies (pre-registered, nothing tuned):** signal on closes up to t, fill at the t+1 open.
  `MOM_12_1` (t-252 to t-21, monthly, first session after the monthly expiry), `REV_5D` (weekly, long
  losers), `HIGH_52W` (close / 252-session max, monthly). All three use the same >= 260-session history
  rule. Rebalance targets are the full equal-notional book, so drift is traded back.
- **Costs per order:** brokerage INR 20, futures STT on sells 0.01% to 2024-09-30, 0.02% to 2026-03-31, 0.05%
  from 2026-04-01 (the rate the intraday review already assumes), exchange 0.0019%, SEBI 0.0001%, stamp
  0.002% on buys, GST 18% on brokerage + exchange + SEBI. Half-spread 0.04% per fill (0.08% at 2x). A roll is
  a full round trip at the close. `execution/costs.py` is options-only, so the futures model lives in the
  module. Factor-level reference capital is INR 1 crore (brokerage is about nil there).
- **Factor level:** equal notional, 1x capital long plus 1x short, simple (non-compounded) %/yr like the MCX
  review. **Tradable level:** whole lots, 1 lot per name, margin 20% of notional (SPAN plus exposure, no
  credit for hedging), margin cap 60% of capital (gross notional <= 3x capital), lighter side adds its
  next-ranked name that fits. Flat if fewer than 2 names fit on a side.
- **Protocol:** dev 2011-19 picks; the other three windows are reported only. Dev score = %/yr / max DD with
  >= 5 positive years.

## 2. Factor level, long minus short, base costs (simple %/yr, MTM max DD)

| Strategy | 2011-19 (dev) | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 | Dev +yrs | Dev Sharpe |
|---|---|---|---|---|---|---|
| **`MOM_12_1` (dev pick)** | **+5.0% (51%)** | -0.1% (55%) | -6.7% (24%) | -5.9% (23%) | 5/9 | 0.25 |
| `REV_5D` | -11.9% (114%) | +4.6% (30%) | -8.9% (33%) | -7.1% (31%) | 1/9 | -0.64 |
| `HIGH_52W` | +3.4% (44%) | -11.5% (69%) | -2.6% (21%) | -5.9% (22%) | 5/9 | 0.15 |
| `MOM_12_1` 2x slip | +2.5% (56%) | -2.7% (60%) | -9.3% (26%) | -8.6% (25%) | | 0.12 |
| `REV_5D` 2x slip | -20.3% (185%) | -3.9% (42%) | -17.4% (47%) | -15.7% (43%) | | -1.09 |
| `HIGH_52W` 2x slip | +0.8% (48%) | -14.4% (76%) | -5.3% (24%) | -8.7% (25%) | | 0.03 |

Cost structure (dev, base): `MOM_12_1` gross +8.4%/yr, costs 3.4% (of which rolls 2.5%), turnover 31x gross
book per year. `REV_5D` gross -0.7%, costs 11.2%, turnover 105x. `HIGH_52W` gross +7.0%, costs 3.6%.
Confirmation gross for `MOM_12_1`: +3.4% (2020-Jul24), -2.6% (Jul24-Nov26). The effect shrinks to nothing
before costs, and costs (3.5-4.3%/yr) then decide. `REV_5D` has positive gross in 2020-26 (+15.9%, +4.4%)
but weekly costs of 11-14%/yr eat all of it.

`MOM_12_1` by year, net %: 2011 +45.8, 2012 -22.8, 2013 -10.5, 2014 -22.1, 2015 +14.0, 2016 -4.0, 2017
+17.7, 2018 +6.8, 2019 +20.3, 2020 -29.3, 2021 -5.4, 2022 -1.8, 2023 +23.5, 2024 +13.9, 2025 -7.2, 2026
-10.0. One year (2011) provides most of the dev total, and 2020 gives half of it back (momentum crash).

### Where any edge comes from (base costs, simple %/yr)

| Variant | 2011-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| `MOM_12_1` long leg raw | +4.8% (28%) | +23.0% (41%) | -1.5% (30%) | +4.6% (24%) |
| Equal-weight universe | -0.3% (47%) | +20.0% (44%) | -1.8% (25%) | +3.8% (16%) |
| `MOM_12_1` long minus EW | +1.5% (26%) | -0.8% (35%) | -3.9% (13%) | -3.6% (13%) |
| `HIGH_52W` long leg raw | +2.1% (27%) | +16.2% (36%) | +2.0% (21%) | +6.5% (16%) |
| `HIGH_52W` long minus EW | -1.2% (32%) | -7.5% (44%) | -0.4% (9%) | -1.6% (9%) |
| `REV_5D` long leg raw | -6.7% (80%) | +20.2% (58%) | -4.6% (24%) | +1.6% (21%) |
| `REV_5D` long minus EW | -10.6% (102%) | -3.5% (34%) | -7.0% (22%) | -6.5% (21%) |

(Futures returns exclude the cost of carry, so the raw long leg is a market-beta book.) Gross of costs, the
momentum long leg did beat the universe by about 4.6%/yr in dev. The hedged long-minus-EW book then pays
about 3.2%/yr of costs on 120 names plus rolls and keeps +1.5%. The long-short books are mostly long-leg
beta plus a short leg that loses money in bull phases.

## 3. Tradable level, whole lots, `MOM_12_1` (simple %/yr on capital, MTM max DD; base costs)

| Capital | Avg positions (all) | Flat at rebalance | 2011-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|---|---|
| INR 4L | 0.9 | 82% | +11.1% (68%) | 0 (never trades) | 0 | 0 |
| INR 10L | 5.4 | 28% | +32.9% (48%) | -18.9% (147%) | -13.7% (79%) | -18.1% (82%) |
| INR 25L | 15.5 | 0% | +15.9% (42%) | +15.4% (78%) | +36.2% (35%) | +36.8% (38%) |

- **INR 4L cannot hold a portfolio.** Median contract value is INR 2.7L (2012), 5.5L (2016), 6.4L (2020),
  8.2L (2024), 7.3L (2026). The 60% margin cap is INR 2.4L = 12L gross, so two names per side (about 28L
  gross at today's lots) never fit. The +11.1% in dev comes from 2011-13 when lots were INR 2-3L, with 0.9
  positions on average, a 68% drawdown and no diversification.
- **The tradable results contradict each other.** Same strategy, same window: 10L loses 18.9%/yr, 25L earns
  +15.4%; in Jul24-Nov26 the fractional factor level loses 6.7% and 25L earns +36%. With 5-15 names these
  are stock-picking draws, not evidence of an edge. Drawdowns of 78-147% of capital are leverage up to 3x
  capital on a long/short book.
- `REV_5D` lots: costs 8-18%/yr, 10L and 25L lose 31-43%/yr in dev. `HIGH_52W` lots: dev +8-10%, then -27%
  and -20% (2020-Jul24).
- 2x slippage at 25L `MOM_12_1`: +12.1%, +11.3%, +32.2%, +32.6%. Full tables are in
  `data/nse_bhavcopy/stock_factors/report.json`.

## 4. Combination with the live NSE book (`SWING_CREDIT + FAR_STRANGLE`, `MOM_12_1`)

The NSE book is rebuilt with the same `DailyMarket` + `run_playbook_backtest` code as the MCX review (INR 4L,
numbers match that doc). Sleeve P&L is added to it; combined %/yr is on total capital (4L + sleeve capital).

| Book | 2011-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| NSE live book (4L) | +0.5% (6.0%) | +12.1% (9.9%) | +11.7% (3.1%) | +11.5% (3.2%) |
| `MOM_12_1` factor LS at 4L-equivalent | +5.0% (51%) | -0.1% (55%) | -6.7% (24%) | -5.9% (23%) |
| Combined (NSE + factor LS, capital 8L) | +2.8% (29.4%) | +6.0% (17.2%) | +2.5% (11.7%) | +2.8% (11.8%) |
| Combined, factor LS at 2x slippage | +1.5% (32.2%) | +4.7% (18.4%) | +1.2% (12.2%) | +1.5% (12.2%) |
| Combined (NSE + 25L lots, capital 29L) | +13.8% (38.6%) | +15.0% (68.0%) | +32.8% (30.4%) | +33.3% (32.9%) |

| Correlation with the NSE book daily P&L | 2011-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| Factor LS weekly / monthly | -0.04 / -0.11 | +0.08 / -0.17 | -0.04 / -0.14 | -0.03 / -0.07 |
| 25L lots weekly / monthly | -0.03 / -0.20 | +0.05 / -0.18 | -0.12 / -0.20 | -0.13 / -0.11 |

The correlation is low, as hoped, but a zero-return stream is also uncorrelated. Adding the factor sleeve
halves the return on capital and multiplies drawdown by 1.7-5x in every window (3.1% to 11.7% in Jul24-Nov26,
9.9% to 17.2% in 2020-Jul24). The 25L combined line looks large only because the sleeve is 6x the NSE book
and its own 30-70% drawdowns dominate; it is the noisy 15-name result from section 3.

## 5. Cash-equity proxy, long-only `MOM_12_1`, INR 4L (price returns, no dividends)

Top-quintile equal weight, monthly, fractional shares. Delivery costs: STT 0.1% each side, stamp 0.015% on
buys, brokerage 0, DP INR 15 + GST per sell, exchange 0.003%, half-spread 0.04%. Cash holdings never roll.
The futures price series plus a flat 5.5%/yr net carry stands in for the stock's price return (no spot
history exists for most names before 2024).

| Book | 2011-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| Long momentum quintile | +10.0% (23%) | +28.4% (40%) | +4.0% (27%) | +10.2% (22%) |
| Same at 2x slippage | +9.7% (23%) | +28.1% (40%) | +3.7% (27%) | +9.8% (23%) |
| Equal-weight 100-name universe | +3.7% (38%) | +23.9% (43%) | +2.4% (23%) | +8.0% (15%) |
| NIFTY spot (price) | +8.8% (28%) | +17.6% (46%) | +2.9% (16%) | +6.2% (14%) |

Cost drag is only 1.8%/yr (turnover 7x). The momentum quintile beat the equal-weight universe by +6.3,
+4.5, +1.7 and +2.2 pts/yr, and NIFTY by +1.2, +10.8, +1.1 and +4.0. Dev Sharpe 0.51 vs NIFTY 0.58, and
positive years 6/9 vs NIFTY 7/9.

## 6. Why this is weak, and what to take from it

1. **Costs.** A monthly futures long/short book pays 3.4-4.3%/yr (rolls alone 2.5-3.1%) against a gross
   edge of 8% in dev that falls to +3% and then negative. Weekly reversal pays 11-14%/yr.
2. **The edge does not survive time.** Net %/yr at factor level: +5.0, -0.1, -6.7, -5.9 for `MOM_12_1`;
   `HIGH_52W` +3.4, -11.5, -2.6, -5.9. 2011 alone is most of the dev total.
3. **Drawdowns are 24-55%** on 1x gross per side, in books that have no stops.
4. **Small-capital reality.** 4L holds nothing. 10-25L holds 5-15 names with results that flip sign
   between capital levels in the same window.
5. **The cash long-only result is the only positive, and it is a market-beta plus tilt story.** The
   benchmark is an equal-weight list of the 100 most liquid F&O stocks, which includes many names that
   collapsed (RCOM, DHFL, JETAIRWAYS...), so it is an easy bar: NIFTY's dev return is 5 pts higher. Versus
   NIFTY the margin is +1.2 pts/yr in dev. The last two windows are 2-3 years. Dividends are excluded from
   all three books. It also holds names with 20-45% drawdowns on pledged collateral, where a haircut
   or margin call matters more than the extra 1-5 pts.

Verdict by the pre-registered bar: no strategy has a positive net return in dev and in all three
confirmation windows at base and 2x slippage. Nothing is deployed and `config/settings.yaml` is untouched.

## 7. Caveats and assumptions to double-check

- **An F&O-only advisory bot would need new instruments and a large capital base to run this live.** It
  currently handles NIFTY/BANKNIFTY options only. Stock futures need a stock-level data path, lot and
  margin handling, a roll scheduler and a 5-15 position book; per section 3 the sensible capital is
  25 lakh or more (and then it is a separate sleeve with 30-70% drawdowns, not an add-on).
- Margin is a flat 20% with no hedging benefit; real SPAN on a balanced long/short basket may be lower.
  Margin is not recomputed between rebalances (a book can drift past the 60% cap).
- STT 0.02%/0.05% is taken from the task brief and the intraday review, not independently verified.
- Slippage is a flat half-spread of 0.04% at the open, with no impact model. Near-month stock futures are
  liquid but the bottom of a 100-name list in 2011-13 was not; costs there are probably understated.
- Futures returns are price returns minus carry. The cash proxy adds back a flat 5.5%/yr; the rate cycle
  (8% in 2012, 4% in 2021) is ignored. This cancels against the equal-weight universe, not against NIFTY.
- Old-format lot sizes are inferred (89.6% exact, 99.96% within 5% on the UDiFF period). A wrong lot would
  mis-size one contract in the lot portfolios, and could miss a split that has no clean ratio (the
  demergers above).
- Symbol renames (a ticker change breaks the series and restarts the 260-session history) are not mapped.
- Universe membership uses only the futures list that day. Nothing uses the later fate of a stock, so
  survivorship is not an issue, but delisted names are priced on whatever the last traded close was.
- Positions that lose their futures data are force-closed at the last close with costs; the count is small.

## Reproduce

```bash
uv run python -m ai_automator.backtest.stock_factors build-panel    # ~30 s, 6 processes
uv run python -m ai_automator.backtest.stock_factors report         # ~1 min, plus ~6 min and ~2 GB
                                                                    # the first time for the NSE book
uv run python -m pytest tests/test_stock_factors.py -q
```

`report` writes `data/nse_bhavcopy/stock_factors/report.json` (all variants, lot and capital levels, the
list of excluded corporate-action days, universe size by year). The NSE live-book P&L is cached in
`data/nse_bhavcopy/stock_factors/nse_live_daily.json`; delete it to recompute. `--skip-nse` skips the
combination section.
