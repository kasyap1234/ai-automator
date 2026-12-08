# Code audit and live-book re-baseline, 2026-12-05

**Verdict:** I found and fixed 16 bugs: 8 in the live daemon, 6 in the backtest and data path,
and 2 in config and the backtest calendar. With the fixes and the corrected data,
**FAR_STRANGLE no longer shows an edge.** In Jul24–Nov26 it makes +0.4 %/yr with close-only
stops and −0.7 %/yr with intraday stops; the earlier figure was about +4.9 %/yr. The fall comes
from one real gap week that the old backtest skipped because of a calendar bug.
SWING_CREDIT is essentially unchanged. **Decision (user, 2026-12-05):** FAR_STRANGLE is off
the live book and runs as the FS_NIFTY shadow book.

The audit was three independent read-only reviewers (live daemon, strategy/risk, backtest).
I checked each finding before fixing it, and every fix has a regression test (196 tests pass).

## 1. Live daemon fixes

| # | Where | Bug | Fix |
|---|---|---|---|
| 1 | `interfaces/telegram.py` `_post` | An entry advisory was retried after a read timeout or 5xx, when Telegram may already have delivered it. That meant a duplicate trade card, with no ENTRY_UNCONFIRMED notice. | Entries are sent at most once. They retry only on errors raised before a connection was made, or on HTTP 429. Alerts keep at-least-once delivery. |
| 2 | `runtime/orchestrator.py` | FAR_STRANGLE has no spot stop. When its leg quotes failed, or a short leg had no ask, its premium stop went off with no warning. | New `_warn_blind_premium_stops`: after 10 consecutive checks (about 5 min) with unmarkable legs, the trader gets one urgent "EXIT MONITORING BLIND" alert per advisory per day. |
| 3 | orchestrator / `live_runner.py` | `/pause` lived only in memory. A crash, an OOM kill or a deploy resumed entries without saying so. | The pause flag is stored in `state.db` (new `runtime_flags` table). The startup "online" message says when entries are paused. |
| 4 | orchestrator / `shadow.py` | A corrupt or unwritable shadow book file stopped the daemon from starting. | Each book is built inside try/except. A failing book is logged and skipped. |
| 5 | orchestrator `run_decision_cycle` | Shadow books were not scored on cycles where live was paused or blocked, so they undercounted trades on exactly those days. | The blocked path still fetches the slot's inputs and scores the shadow books. Live proposals are dropped. |
| 6 | `live_runner.py` | A `/closed` sent while the daemon was down for more than 10 minutes was dropped silently, so its risk stayed reserved. | The bot now replies that it ignored the stale command and asks for it to be resent. |
| 7 | `live_runner.py` | When the startup feed ping failed, the deferred startup retry never ran. | The reconciled flag is set only when the check succeeds. |
| 8 | `data/upstox_provider.py` | The symbol and key maps were never pruned, so they grew with every expired contract. | Both maps are rebuilt on each daily instrument reload. |

## 2. Backtest and data fixes

| # | Where | Bug | Effect |
|---|---|---|---|
| 9 | `strategies/playbook.py` `_far_strangle` | Backtests counted sessions to expiry with the live holiday list. That list knows only 2026, so movable holidays in older years counted as sessions. | 19 of 517 NIFTY expiry weeks had a wrong or missing entry. `MarketContext.sessions_to_expiry` is now filled by the caller: live uses the NSE calendar, `DailyMarket` uses the dataset's own days. |
| 10 | `data/nse_bhavcopy.py` `_weekdays` | Weekend special sessions were never downloaded. | Four full Budget sessions were missing: 2015-02-28, 2020-02-01, 2025-02-01 and 2026-02-01. All four are now downloaded and listed in `_BUNDLED_SPECIAL`. The observed-days calendar also counts a special day as a session when the data lacks it. |
| 11 | `data/nse_bhavcopy.py` `download_range` | A 404 on a file NSE had not published yet was recorded as a permanent holiday. | 2026-12-03 was missing from `fo_daily.parquet`. 404s from the last 4 days are no longer recorded. The day has been downloaded and both datasets rebuilt. |
| 12 | `backtest/intraday_stops.py` | The intraday stop stress skipped `short_strangle`, so FAR_STRANGLE was never stopped intraday, even though live checks its premium stop every 30 s. | FAR_STRANGLE is now stress-tested: premium stop only, no width cap. |
| 13 | `backtest/daily_market.py` `day_leg_prints` | For untraded legs, the stress implied vol from the bhavcopy close, which is the last traded close carried forward and possibly days old. | Untraded legs now use today's modelled close, the same price the close snapshot uses. |
| 14 | `backtest/far_strangle.py` | Wing charges were added after the P&L was computed, so the WING variants never paid them. | Wings are now charged a buy and a sell before the P&L. The naked results are unchanged. |

Config and minor items:
- **#15:** `rules_strategies` and `naked_strategies` are now checked against the playbook. A typo used to load fine, then raise `KeyError` in every decision cycle.
- **#16:** the lint errors in `tests/test_collateral_and_risk_gate.py` are fixed.

Found but not changed:
- **Naked stop wording.** The FAR_STRANGLE alert tells the trader to put a broker stop-loss on each leg at 3x that leg's sale price. The backtest and the tracker stop on the combined cost reaching 3x the total credit. A close-only re-run with per-leg stops changed 16 of 514 trades and was not worse. But intraday broker stops trigger more often than that model shows. This rule is the user's to set.
- **Spot stop strike.** When the exact short strike has no two-sided quote, the plan sells a strike further out, but the spot stop stays at the intended strike. It fires one strike early, the same way in live and backtest. This is rare.

## 3. Re-baseline: the live book with fixes and corrected data

Setup:
- Live config (`config/settings.yaml`): SWING_CREDIT + FAR_STRANGLE on NIFTY + BANKNIFTY, INR 4L, live parity.
- Simple %/yr on capital, with MTM max drawdown.
- "Close-only" = stops checked at 09:15/15:15. "Anchored" = intraday stop stress.

| Window | Book close-only | Book anchored | SWING_CREDIT close-only | FAR_STRANGLE close-only | FAR_STRANGLE anchored |
|---|---|---|---|---|---|
| 2010-19 | +0.47 (DD 6.5%) | +0.54 (4.9%) | +0.45 | +0.02 (1 trade) | +0.02 |
| 2020-Jul24 | +12.4 (16.4%) | +10.7 (12.3%) | +11.75 | +0.61 (26 trades) | +0.61 |
| Jul24-Nov26 | +6.7 (11.2%) | +5.4 (12.6%) | +6.28 | **+0.42** (70 trades, 84% win) | **−0.71** |
| Nov24-Nov26 | +5.9 (11.2%) | +4.2 (12.6%) | +5.56 | **+0.35** | **−0.92** |

Before the fixes, the book returned +0.5 / +12.2 / +10.7 / +10.7 %/yr and FAR_STRANGLE about
+4.9 %/yr in Jul24–Nov26 (see `strategy-review-round3-2026-12-05.md`).

**Why FAR_STRANGLE collapsed: the 2026 Budget week, a real event.**
- The rule enters at 15:15 two sessions before expiry. For the 2026-02-03 expiry that is
  Sunday 2026-02-01, the Budget session. Live would have entered that day too.
- The trade sold the 25450 CE at 16.7 and the 24200 PE at 23.5, with NIFTY at 24,825 after a 2% fall on Budget day.
- NIFTY rose to 25,088 on 02-02. It then opened the expiry day far above the call strike and
  closed at 25,728, up 2.6% on the day. The CE opened at 600.
- The stop triggered at the open: **−38.6k on one lot**, about 9.7% of capital in one day.
- The old backtest never saw this week. It used a calendar without the Budget Sunday and data
  without the session, so it skipped the entry.

Without that one trade, Jul24–Nov26 would be about +4.5 %/yr. That is the trade-off with this
strategy: many small wins, then one gap week that takes them all back. Over this window, the
net is about zero.

Close-only and anchored also differ by about 1.1 pts/yr, because live stops the strangle
intraday and some of those stops would have recovered by the close.

**Applied.** FAR_STRANGLE is off the live book and scored as the `FS_NIFTY` shadow book. SWING_CREDIT alone is about +6 %/yr in the current era with about 3% drawdown.

## Reproduce

Rebuild the datasets after downloading the weekend sessions and 2026-12-03:
```bash
uv run python -m ai_automator.data.nse_bhavcopy download --start 2026-02-01 --end 2026-02-01
uv run python -m ai_automator.data.nse_bhavcopy download --exchange NSE_OLD --start 2015-02-28 --end 2015-02-28
uv run python -m ai_automator.data.nse_bhavcopy build && uv run python -m ai_automator.data.nse_bhavcopy build-old
```

Then run the live config through `run_playbook_backtest`:
- Markets: `DailyMarket(<dataset>, symbols=rules_symbols)`.
- Engine: `EngineConfig(risk=cfg.risk, params=PlaybookParams(enabled=rules_strategies), intraday_stops=None | "anchored")`.
- Windows: as in the table.
