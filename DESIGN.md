# AI F&O Discretionary Trader — System Design

## 1. Core Philosophy
- **Deterministic Math in Python, Discretion in the AI:** Quantitative structure, derivatives flow, option liquidity, position sizing, and hard risk controls are computed deterministically in Python (`₹0` token cost, zero math hallucinations). The AI only receives pre-verified math, rendered multi-timeframe candlestick charts, and event context to make human-like discretionary trade decisions.
- **Safety First:** Hard risk limits, dual-layer stop triggers, spread sequencing, and end-of-day MIS square-off live strictly outside the LLM in deterministic Python.

## 2. Infrastructure, Broker & Margin Model
- **Broker & MCP Backbone:** **OpenAlgo + OpenAlgo MCP** on Zerodha Kite Connect.
  - Provides built-in **Analyzer (Paper Trading) mode**, live/historical data endpoints, option chains/Greeks, and 40+ MCP tools.
  - Stage-1 scanning of the ~200-stock F&O universe runs via direct Python HTTP/WebSocket calls to OpenAlgo rather than bottlenecking on MCP tool turns; MCP handles AI inspection and order execution.
- **Universe & Instruments:**
  - **Scanned:** Full NSE F&O universe (~200 stocks) + Indices (`NIFTY`, `BANKNIFTY`, `FINNIFTY`, `MIDCPNIFTY`, `SENSEX`).
  - **Executed:** **Defined-Risk Options only** (Option Buying + Hedged Debit/Credit Spreads & Iron Flies) on indices and liquid F&O stocks.
- **Horizon & Margin Model:**
  - **Intraday MIS only** for V1 (`09:30–14:30 IST` entries, flat by `15:10 IST`), eliminating overnight gap risk, stock-option physical-delivery spikes, and Delayed Payment Charges (DPC). Architecture remains cleanly extensible to NRML swing in future versions.
  - **Collateral Mix:** `70% LIQUIDBEES` (cash-equivalent, ~10% haircut) + `30% NIFTYBEES` (equity collateral), satisfying the 50:50 cash-to-collateral rule automatically.
  - **Spread Execution Sequencing:** Mandatory **Buy-leg-first on Entry** (instant hedge margin benefit) and **Short-leg-first on Exit** (prevents temporary naked peak-margin spikes/penalties).

## 3. Stage-1 Deterministic Math Engine, Liquidity & Expiry Filters
- **3-Pillar Universe Scoring (Pure Python):**
  1. **MTF Market Structure:** `1d`, `1h`, `15m`, `5m` zero-lookahead fractal swing pivots, trend classification (`UPTREND`, `DOWNTREND`, `RANGE`, `CHOPPY`), BOS/CHoCH, PDH/PDL/PDC, ORB High/Low, intraday VWAP ±1σ/2σ bands, ATR(14), RVOL, and clustered HTF S/R levels.
  2. **Derivatives / OI Flow:** Futures basis, Futures OI buildup classification (`LONG_BUILDUP`, `SHORT_BUILDUP`, `SHORT_COVERING`, `LONG_UNWINDING`), Call/Put OI walls, top ΔOI strikes, PCR (OI & Volume), exact **Max Pain**, ATM IV, and IV skew.
  3. **Breadth & Relative Strength:** Full-universe F&O Advance/Decline ratio, India VIX, sector breadth, and stock RS vs. NIFTY and Sector.
- **Strict Option Liquidity Gate:** Drops underlyings whose ATM ± 5 option chain fails `bid_ask_spread <= 1.5%`, `oi >= min_atm_oi`, `volume >= min_atm_volume`, or `ltp >= min_option_ltp`. Illiquid stocks still contribute to market breadth but never enter the AI trade shortlist.
- **0DTE Auto-Roll:** Skips `DTE == 0` on weekly indices (`NIFTY`, `SENSEX`) and skips `DTE <= 2` on monthly stock options / monthly indices, selecting the next liquid expiry and building an ATM ± 5 strike menu.
- **Multimodal Brief:** Outputs structured `CandidateBrief` JSON + dual-panel `mplfinance` (`15m` + `5m`) candlestick PNGs + filtered `EventCalendar` items.

## 4. Stage-2 AI Brain, Risk Gate & Execution
- **2-Stage Funnel & Wakeup Cadence:**
  - Stage 1 scores all ~200 underlyings continuously in Python and shortlists the top `N` candidates.
  - Stage 2 wakes the AI on scheduled **15-minute candle closes** plus **instant event triggers** (BOS/CHoCH, ORB breakout, RVOL spike, OI spike, or open-position alert).
- **Tiered LangGraph Architecture (Fully Discretionary):**
  - *VLM Screener* → *Discretionary Trader* → *Devil's Advocate Critique* → strict Pydantic `TradePlan` (`BUY_OPTION`, `DEBIT_SPREAD`, `CREDIT_SPREAD`, `IRON_FLY`, `MANAGE`, `EXIT`, or `NO_TRADE`).
- **3 Pluggable LLM Backends (1-line YAML swap):**
  - `codex_cli` (**default** via `codex exec -i ... --output-schema ...` on OpenAI/Codex subscription)
  - `claude_sdk` (Claude Agent SDK / credits)
  - `litellm` (API fallback & side-by-side Replay A/B benchmarks)
- **Deterministic Risk Gate (Aggressive Intraday Defaults, YAML-Configurable):**
  - Max **2.0% risk per trade**, **5.0% daily drawdown kill-switch**, max **5 concurrent trades** (max **2 correlated** per sector/index), max **80.0% collateral utilization**, min **1:1.2 R:R**, duplicate-order lock, SEBI Market Protection (MPP).
  - **Session Discipline:** Entries `09:30–14:30 IST`; **30-min symbol cooldown** & max **2 attempts/symbol/day** after SL; **45-min pause + 0.5x size** after 2 consecutive losses.
- **Active Management & Dual-Layer Stops:**
  - Underlying Spot/Futures structure invalidation + hard ≤ 2% rupee max-loss cap + `15:10 IST` auto-square-off.
  - AI may tighten trails, book partials, or exit early on thesis invalidation; **strictly forbidden from widening stops**.
- **Smart Limit-Chase + Auto-Unwind:** Aggressive limit orders (1–2 ticks across touch), re-priced up to 3x over ~10s; orphaned Leg 1 is immediately unwound with MPP if Leg 2 fails.

## 5. Replay, Memory, Operations & 4-Milestone Roadmap
- **Pure-Real Historical Replay:** Built-in `SessionRecorder` captures live candles, option chains, and breadth into Parquet (`data/recordings/<session_id>/`), plus generic CSV/Parquet importers. **No synthetic Black-Scholes option pricing**; `ParquetReplayProvider` enforces strict `timestamp <= clock.now` zero-lookahead isolation.
- **Memory & EOD Reflection:** SQLite trade/decision journal + automated `15:30 IST` EOD Reflection updating a capped, human-reviewable `Trader Lessons` store.
- **Crash Recovery & Watchdog:** SQLite state persistence, startup OpenAlgo position reconciliation, `08:55 IST` Telegram login/margin check, and >30s feed-disconnect alert.
- **2-Phase Rollout:** Phase 1 OpenAlgo Analyzer (Paper Autopilot + Web UI + Telegram) → Phase 2 Early Live Copilot Approval → Phase 3 Full Autopilot on Static IP VPS.

### Build Roadmap
1. **Milestone 1 (Current):** Project scaffold, typed YAML config, OpenAlgo + Parquet Replay data layer + Session Recorder, 3-pillar F&O math/liquidity/0DTE engine, `mplfinance` MTF chart renderer, CLI, and unit/E2E tests.
2. **Milestone 2:** Deterministic Risk Gate, OpenAlgo MCP execution bridge, buy-first/short-first spread sequencer, Smart Limit-Chase + Auto-Unwind, and Dual-Layer Stop / 3:10 PM exit watcher.
3. **Milestone 3:** LangGraph tiered VLM + Trader/Devil's Advocate debate core, pluggable `codex_cli` / `claude_sdk` / `litellm` adapters, SQLite journal, and 3:30 PM EOD Reflection.
4. **Milestone 4:** FastAPI Web Dashboard, Telegram Copilot/Alerts + Watchdog, startup reconciler, and full Historical Replay verification.
