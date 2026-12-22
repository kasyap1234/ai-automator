# MCX Mini/Micro Trend-Following Backtest, 2026-12-05

> **Code removed 2026-12-22** (rejected). To reproduce, check out commit 3915077.

**Verdict: Fail / Do not deploy.** Across 16+ years (2010–2026) on INR 4L capital (pure trading returns, excluding pledge yield), none of the five pre-registered daily trend-following strategies on MCX Mini/Micro futures (`CRUDEOILM`, `NATGASMINI`, `GOLDTEN`, `SILVERMIC`) deliver a durable risk-adjusted return boost over the live NSE book (`SWING_CREDIT + FAR_STRANGLE`). Live `config/settings.yaml` is unchanged.

## 1. Method & Cost Model (`ai_automator.backtest.mcx_trend`)

- **Data:** Daily OHLCV (`2010-01-01` to `2026-12-04`) from `yfinance` (`CL=F`, `NG=F`, `GC=F`, `SI=F`, `INR=X`), converted to MCX Mini/Micro INR terms and calibrated against real Upstox 2026 MCX futures and Upstox `GOLDBEES` (`2010–2026`).
- **Execution:** Zero-lookahead signals at day `t` close, executed at day `t+1` open (`5 bps` half-spread; `10 bps` at 2× stress). Intraday ATR stops checked on day `t+1` high/low: gap-through-stop fills at `open ± 15 bps` (`30 bps` at 2× stress); intraday touch fills at `stop ± 15 bps`.
- **MCX Statutory Charges:** ₹20 flat brokerage per order, `0.01%` CTT on SELL turnover only, `0.0021%` exchange+clearing both sides, `0.0001%` SEBI both sides, `0.002%` stamp duty on BUY turnover only, `18%` GST on `(brokerage + exchange + SEBI)`. Positions held across scheduled roll months (`12/yr` Crude/NatGas, `6/yr` Gold, `5/yr` Silver) pay a full round-trip rollover charge + `2 × half-spread`.
- **Sizing & Margin Cap:** `2.0%` risk per trade (`₹8,000`), admitting 1 lot up to `3.5%` (`₹14,000`), and capping total concurrent MCX margin at `45%` of ₹4L (`₹1,80,000`) so unified margin remains available for the NSE book. `TSMOM` sizes to `10%` annualized vol target per commodity (`20d` realized vol), respecting the same `45%` margin cap.

Reproduce:
```bash
uv run --with yfinance python -m ai_automator.backtest.mcx_trend --fetch
uv run python -m ai_automator.backtest.mcx_trend --report
```

## 2. Five Pre-Registered Strategies (INR 4L, Base Costs, Simple %/yr / MTM Max DD)

| Strategy | 2010-19 (Dev) | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 | Dev Pos Yrs |
|---|---|---|---|---|---|
| `DONCHIAN_20_10` | -0.17% (34.6%) | +0.87% (32.2%) | +13.52% (13.7%) | +16.98% (12.3%) | 6/10 |
| **`DONCHIAN_55_20` (Dev Pick)** | **+2.38% (14.8%)** | **+0.37% (28.7%)** | **+0.50% (13.0%)** | **+2.83% (12.5%)** | **6/10** |
| `EMA_20_60` | -5.99% (68.3%) | -5.11% (48.8%) | +8.01% (15.4%) | +7.97% (15.7%) | 4/10 |
| `TSMOM_60` | -5.44% (78.5%) | +4.48% (39.8%) | +38.17% (33.1%) | +46.15% (32.6%) | 4/10 |
| `TSMOM_120` | +0.52% (55.5%) | +17.08% (31.4%) | +33.77% (41.4%) | +31.44% (43.6%) | 6/10 |

- **`DONCHIAN_20_10`, `EMA_20_60`, `TSMOM_60` failed `2010-19` dev outright.**
- **`TSMOM_120`** only barely scraped `+0.52%/yr` in `2010-19` with a **55.5% max drawdown** (`-₹1.03L` worst month in dev; `-₹2.04L` single-day loss and **41–44% DD** in 2024–26 — uninvestable on ₹4L because un-stopped vol-targeted futures hold oversized bullion/energy swings).
- **`DONCHIAN_55_20`** won `2010-19` strictly on dev (`+2.38%/yr`, `14.8%` DD, `6/10` positive years, `200` trades), so it was carried to confirmation.

## 3. `DONCHIAN_55_20` Confirmation, Stress, and NSE Combined Book (INR 4L)

Combined with the live NSE book (`SWING_CREDIT + FAR_STRANGLE` on `NIFTY + BANKNIFTY`, live parity via `DailyMarket` + `run_playbook_backtest`), simple %/yr (CAGR % / MTM max DD %):

| Book | 2010-19 | 2020-Jul24 | Jul24-Nov26 | Nov24-Nov26 |
|---|---|---|---|---|
| **NSE Live Book Only** | +0.47% (+0.46% / 6.0%) | +12.05% (+10.07% / 9.9%) | +11.71% (+10.91% / 3.1%) | +11.46% (+10.86% / 3.2%) |
| **MCX `DONCHIAN_55_20` Only** | +2.38% (+2.16% / 14.8%) | +0.37% (+0.37% / 28.7%) | +0.50% (+0.50% / 13.0%) | +2.83% (+2.79% / 12.5%) |
| MCX 2× Slippage (`10/30 bps`) | +0.84% (+0.81% / 19.3%) | **-0.80%** (-0.81% / 31.8%) | **-0.37%** (-0.37% / 13.5%) | +1.99% (+1.97% / 12.9%) |
| MCX Jump-Capped (`<=10%/day`) | +2.58% (+2.32% / 14.4%) | **-1.25%** (-1.28% / 30.8%) | **-0.37%** (-0.37% / 14.0%) | +1.83% (+1.81% / 13.4%) |
| **Combined (NSE + MCX)** | +2.85% (+2.54% / 14.1%) | +12.43% (+10.34% / 13.6%) | +12.21% (+11.35% / 7.7%) | +14.28% (+13.36% / 7.7%) |
| Combined 2× MCX Slippage | +1.31% (+1.24% / 16.6%) | +11.25% (+9.50% / 14.7%) | +11.34% (+10.59% / 8.2%) | +13.44% (+12.62% / 8.2%) |

### Correlation & Tail Behavior (NSE vs MCX `DONCHIAN_55_20`)

| Window | Weekly Corr | Monthly Corr | NSE Worst 10 Wks Sum | MCX During NSE Worst 10 Wks | Combined Worst Day |
|---|---|---|---|---|---|
| `2010-19` | +0.052 | +0.038 | -₹52,237 | -₹35,699 | -₹23,281 (vs -₹11,170) |
| `2020-Jul24` | -0.102 | +0.039 | -₹142,692 | +₹48,958 | -₹50,624 (vs -₹29,694) |
| `Jul24-Nov26` | -0.107 | -0.243 | -₹63,595 | +₹24,150 | -₹17,988 (vs -₹12,765) |
| `Nov24-Nov26` | -0.142 | -0.289 | -₹56,961 | +₹33,192 | -₹17,988 (vs -₹12,765) |

- While MCX did offset NSE during NSE's worst 10 weeks in `2020-26`, **net return added in `2020-Jul24` and `Jul24-Nov26` was only +0.37% to +0.50%/yr (negative at 2× slippage or 10% jump-capped)**, while **more than doubling combined drawdown in `Jul24-Nov26` (3.1% → 7.7%) and `2010-19` (6.0% → 14.1%)**.

## 4. Per-Commodity & Long/Short Diagnostics (`DONCHIAN_55_20`)

| Commodity | 2010-19 (L / S) | 2020-Jul24 (L / S) | Jul24-Nov26 (L / S) | Nov24-Nov26 (L / S) |
|---|---|---|---|---|
| `CRUDEOILM` | +₹58.3k (+10.2k / +48.1k) | +₹79.6k (+26.5k / +53.0k) | -₹2.3k (+6.5k / -8.9k) | -₹0.1k (+6.5k / -6.6k) |
| `NATGASMINI` | **-₹44.5k** (-18.2k / -26.2k) | **-₹40.1k** (-13.2k / -27.0k) | **-₹25.8k** (-6.7k / -19.2k) | **-₹24.5k** (-5.3k / -19.2k) |
| `GOLDTEN` | +₹24.3k (+50.0k / -25.7k) | -₹26.2k (+5.9k / -32.1k) | +₹43.9k (+31.6k / +12.3k) | +₹39.1k (+26.8k / +12.3k) |
| `SILVERMIC` | +₹56.2k (+75.0k / -18.8k) | -₹11.1k (+21.1k / -32.2k) | -₹9.2k (+12.0k / -21.1k) | +₹4.8k (+20.5k / -15.6k) |

Why textbook MCX trend-following failed on ₹4L:
1. **`NATGASMINI` lost in every single window (-₹1.10L cumulative, 17–39% win rate):** Natural gas chops aggressively around 55-day levels and suffers severe contango roll jumps (`84` days with `|1d return| > 10%` in `NG=F`).
2. **Shorting bullion in INR fights currency drift:** USD/INR roughly doubled over 2010–2026 (~4.5%/yr upward drift in INR terms), causing `GOLDTEN` and `SILVERMIC` shorts to bleed `-₹44.5k` in `2010-19` and `-₹64.3k` in `2020-Jul24`.
3. **Universe is too narrow & coarse for ₹4L:** Real CTAs smooth trend-following drawdowns across 15–30 uncorrelated global markets. On 4 MCX contracts (with Gold and Silver strongly correlated and 1-lot bullion ATR stops frequently exceeding the `3.5%` = ₹14k cap, skipping `90` signals), drawdowns dominate returns. Even a hindsight-only diagnostic excluding `NATGASMINI` earned only `+3.49% / +2.27% / +3.86%/yr` at `12.9% / 22.3% / 11.8%` DD.

## 5. Proxy Calibration & Honesty Checks

- **Upstox 2026 MCX futures calibration (`data/mcx_research/upstox_mcx_2026.parquet`):**
  - `GOLDTEN` (`duty_factor = 1.1663`): daily return corr **0.9118** (`0.9480` over last 25d), `109` overlap days.
  - `SILVERMIC` (`duty_factor = 1.2515`): daily return corr **0.9452** (`0.9804` over last 25d), `130` overlap days.
  - `CRUDEOILM` (`duty_factor = 1.0`): full-overlap corr `0.8067`, **0.9046** over the last 25d once `CL=F` matched the Dec contract (`89` days, `median_ratio = 0.9744`).
  - `NATGASMINI` (`duty_factor = 1.0`): full-overlap corr `0.5814` (`112` days), caused by `NG=F` rolling from the cheaper Nov contract to the Dec winter contract on `2026-11-27` (`+6.38%` jump in `NG=F` vs `-4.77%` in `NATGASMINI DEC 26`); once on the same Dec contract (`Nov 30 – Dec 4`), prices aligned within ~1% (`314.6 vs 314.7`, `330.6 vs 333.1`).
- **`GOLDBEES` check (zero roll gaps, real Indian customs duty shifts):** Upstox v3 lacks `2011–2014` candles for `GOLDBEES` (so `2010-19` covers 6 years: `2010` + `2015–2019`). Over `2020-Jul24` (`+0.49%` vs `-1.29%` on `GOLDTEN`) and `Jul24-Nov26` (`+2.17%` vs `+5.07%`), neither shows a standalone edge after costs without hindsight filtering.
- **April 2020 negative WTI (`CL=F = -2881 INR` on `2020-04-20`):** `DONCHIAN_55_20` happened to be **short 2 lots** of `CRUDEOILM` from earlier in the crash and exited on the `BAD_PRICE` next-open guard (`2020-04-21` positive open). Even with that tailwind, `2020-Jul24` MCX net return was only `+0.37%/yr` (and `-1.25%/yr` when capping `>10%` single-day jumps).

## 6. Operational Takeaway (TradingView Premium & Next Options)

- **Do not deploy MCX daily trend-following** and do not build a TradingView webhook pipeline for it — the edge fails confirmation on ₹4L.
- **Where pure trading returns (ex-pledge) can still improve without overfitting:**
  1. Complete the **0DTE Strangle (`0.5 EM SL50`)** real-quote verification (`deploy/zero-dte-check.sh`) and **SENSEX** (`SC_SENSEX`) shadow-book evaluation already running.
  2. Automate **15:15 smart limit-chase execution** on `SWING_CREDIT + FAR_STRANGLE` to protect the live fill edge (`~7%/yr` at decision print vs `0.5%/yr` at next open).
  3. Revisit **MCX option selling** (defined-risk/capped strangles on `CRUDEOIL` / `GOLDM`) or **NSE cash-equity momentum** only if/when capital rules allow (e.g., equity ETF pledge substitution or separate cash sleeve).
