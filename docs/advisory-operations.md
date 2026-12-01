# Advisory lifecycle and risk accounting

The daemon sends advice. It does **not** place or close broker orders, confirm fills,
query actual broker funds, or guarantee a stop-loss fill. Strategy definitions and YAML
settings are unchanged by the operational-safety fixes.

## Entry and exit confirmations

- Entry advice is saved **before** sending to Telegram and carries an advisory ID.
  If delivery is uncertain (including a timeout after Telegram accepted it), the entry
  stays `ENTRY_UNCONFIRMED`. Its exposure remains reserved and new entries are blocked.
  Entries are not blindly retried: old prices and a second message are unsafe.
- With automatic tracking enabled, delivered entries become `OPEN`. The existing
  `auto_track_advisories: false` setting still requires `/took SYMBOL` for monitoring.
- A stop, target, expiry, or time exit creates `EXIT_REQUESTED` and a durable Telegram
  outbox item in the **same SQLite transaction**. It is not a broker close. Exposure
  stays reserved, including after delivery/restart, and new entries are blocked until
  reconciliation. Overdue MIS advisories are not silently discarded at the day roll.
- Check `/status` for advisory IDs, reserved statuses, and undelivered alert count.
  After checking that **all legs and quantities** are closed in the broker, use
  `/closed ID NET_PNL_INR`. The signed amount is the whole trade's actual rupee profit
  or loss **after charges**, not points, spot R, or per-lot P&L. For a delivery-uncertain
  entry that you verified was never filled, confirm it with zero P&L.
- Confirmation atomically records operator-reported P&L, updates daily loss/cooldown
  counters, closes the advisory, and cancels obsolete queued exit messages. Repeating
  the command, even after restart or on another date, cannot count the money twice.
  Invalid/non-finite amounts and unauthorized chats are rejected. Confirm promptly on
  the trading day: the ledger dates P&L at confirmation, not an inferred fill time.
- Exit delivery is **at least once**, not exactly once. A lost Telegram response may
  produce a duplicate exit message. Check the advisory ID and broker before acting;
  never open a reverse position merely because an exit alert repeated.

## Pricing and loss guards

- Missing depth remains missing; LTP is never substituted for an executable bid/ask.
  Invalid/crossed quotes cannot generate a premium-profit estimate. Spot outages do
  not suppress option-premium or clock-driven exits; a clock exit can request broker
  action even without any usable market prices.
- Risk sizing for quoted structures uses buys at ask and sells at bid. Spread ratios,
  instrument consistency, and selected-leg spread/OI/volume checks prevent under-hedged
  or illiquid baskets from bypassing validation. The live adapter applies the existing
  per-leg floors (`liquidity.min_leg_oi_lots`, `min_leg_volume_lots`, in lots) and the
  bid/ask-spread cap to **each selected leg**, including protective wings;
  this can reject more entries without changing strategy selection or thresholds.
- Open advisory loss at executable quotes is stored separately as
  `advisory_unrealized_pnl_inr`; it never overwrites broker/paper-position MTM or becomes
  realized P&L. Missing marks block new entries. This is a conservative loss-since-entry
  guard, **not daily mark-to-market return data**: overnight losses are not forgiven at
  midnight, and profitable open trades do not offset other open losses. Estimates are
  before charges and assume the alert's entry prices, not independently verified fills.
- The fallback paper-capital budget is reduced by cumulative net confirmed losses and
  current estimated open losses. It does not compound gains above configured capital.
  Negative cash reduces collateral equity rather than being clipped away. An explicitly
  supplied account snapshot remains authoritative. Broker basket margin, temporary cash
  for buying hedges first, deposits/withdrawals, and fill/quantity reconciliation still
  require a verified account source or operator checks; nominal margin is not assurance
  that the broker will accept the basket.
- The scorecard counts only confirmed-money outcomes, not spot-direction predictions
  or exit instructions. Historical records without confirmed P&L are not relabeled as
  actual wins/losses. Existing daily legacy +/-1 entries are not automatically repaired.

## Before activating an updated daemon

These source changes do not deploy themselves. Do not run two daemon versions against
one trading database. Before an approved restart, back up the database and reconcile
existing broker positions and pending Telegram messages, particularly legacy records
already marked `CLOSED` by the old implementation. The new code cannot infer whether
those historical broker exits happened, reconstruct fills, or repair historical risk
state automatically. New columns and the outbox are additive on first initialization;
test the upgrade on a copy first. The old daemon does not understand the new statuses.

## Exchange calendar (since 2026-12-01)

Positional time exits count NSE F&O sessions, not calendar days or weekdays. Holidays and
weekends do not count towards `max_hold_days`. "N days before expiry" keeps its calendar-day
threshold, but when the threshold day is not a session the exit moves to the last session
before it: a Monday expiry with a 1-day exit closes on Friday at 15:00 (or Thursday when
Friday is a holiday), not at Monday's open. The backtest uses the same rules.

The holiday list comes from Upstox's public `/v2/market/holidays` endpoint (no token),
refreshed once a day and cached in `data/market_holidays.json`; the 2026 list is bundled.
For a year with no published list, weekdays minus the fixed-date national holidays are used
and a warning is logged, so a movable holiday could make a time exit one session late
until the list is published. The daemon also skips decisions, exit checks and the
pre-market message on exchange holidays.

## Backtest measurement (since 2026-12-01)

- Max drawdown, worst day, green days and Sharpe for the whole book and per strategy come
  from daily mark-to-market equity: closed P&L plus every open position at its bid/ask
  liquidation value at the day's last snapshot (exit charges estimated, no slippage).
  `closed_max_dd_pct` / `closed_worst_day_inr` keep the old exit-date booking. Net P&L,
  win rate and profit factor are still per closed trade.
- `EngineConfig.live_parity` (default on) applies the live entry controls: each selected leg
  must pass the bid/ask-spread cap and `min_leg_oi_lots` (volume is not checked: old
  bhavcopies count contracts), open-position losses count in the daily-drawdown gate, and
  realized plus open losses reduce the sizing cash. Sizing still does not compound gains.
- `EngineConfig.entry_fill="next_open"` fixes contracts and lots at the 15:15 decision and
  fills at the next session's open. The default (`"signal"`) still fills on the same daily
  close the signal was computed from, which includes the last 15 minutes of the session.
  Live sits between the two. Neither is a timestamped replay: daily data has no 15:15
  quotes, and stops are still checked only at the open and close unless `intraday_stops` is
  set.
- Historical returns quoted before this change were measured without these controls.
