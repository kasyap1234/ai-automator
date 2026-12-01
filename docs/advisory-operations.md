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
  configured OI/volume floors to **each selected leg**, including protective wings;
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

Backtest daily-equity/Sharpe/drawdown methodology and daily-data timing approximations
are not fixed by this pass. Old performance claims must not be treated as revalidated.
