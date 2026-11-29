"""Deterministic intraday options policy backtester over recorded Upstox Parquet sessions.

Purpose: compare *policy* settings (entry window, sizing, trade caps, structure choice, exit
management) on identical, fixed mechanical signals so that changes to the live advisory bot
can be measured with real recorded option bid/ask prices instead of guessed.

Fidelity notes:
- Entries/exits are sized and gated by the real ``RiskGate`` (time window, daily trade cap,
  cooldowns, consecutive-loss pause, R:R floor, charges filter, lot sizing).
- Option fills use the recorded chain snapshot one 5m bar AFTER the signal bar closes
  (human/Telegram latency), buying at ask and selling at bid plus ``slippage_ticks``.
- Charges use ``compute_leg_charges_inr`` (NSE statutory + brokerage) on every fill.
- Stops/targets trigger on the underlying 5m close, mirroring ``AdvisoryTracker`` alerts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ai_automator.config import AppConfig, RiskConfig
from ai_automator.execution.costs import compute_leg_charges_inr
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    ActivePosition,
    DailyRiskState,
    OrderSide,
    PositionDirection,
    PositionLeg,
    TradeAction,
    TradeLeg,
    TradePlan,
)
from ai_automator.models import OptionType
from ai_automator.risk.gate import RiskGate

Structure = Literal["debit_spread", "buy_option"]

STRIKE_STEP = {"NIFTY": 50.0, "BANKNIFTY": 100.0}
MARGIN_PER_LOT = {"NIFTY": 45_000.0, "BANKNIFTY": 45_000.0}


@dataclass(frozen=True)
class ExitPolicy:
    """Underlying-based exit management applied to every open position."""

    target_r: float = 1.5  # final target, in multiples of initial underlying risk
    partial_at_r: float | None = None  # book `partial_fraction` here and move stop to BE
    partial_fraction: float = 0.5
    trail_atr_mult: float | None = None  # after partial, trail stop at extreme -/+ k*ATR15m
    breakeven_at_r: float | None = None  # move stop to entry once this R is reached


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    risk: RiskConfig
    exit: ExitPolicy = field(default_factory=ExitPolicy)
    structure: Structure = "debit_spread"
    spread_width_steps: dict[str, int] = field(
        default_factory=lambda: {"NIFTY": 6, "BANKNIFTY": 8}
    )
    stop_atr_mult: float = 1.0  # min distance of underlying stop from spot, in ATR15m
    decision_minutes: int = 15  # how often the "AI" wakes up
    slippage_ticks: int = 1


@dataclass
class _OpenTrade:
    pos: ActivePosition
    entry_spot: float
    risk_pts: float
    stop: float
    target: float
    atr: float
    best: float
    lots_open: int
    partial_done: bool = False
    gross_pnl: float = 0.0
    charges: float = 0.0
    hit_stop: bool = False
    exit_reason: str = ""


@dataclass
class TradeRecord:
    trading_date: date
    underlying: str
    direction: str
    action: str
    entry_time: datetime
    exit_time: datetime
    lots: int
    gross_pnl_inr: float
    charges_inr: float
    exit_reason: str

    @property
    def net_pnl_inr(self) -> float:
        return self.gross_pnl_inr - self.charges_inr


@dataclass
class BacktestResult:
    policy: str
    days: int
    trades: list[TradeRecord]
    initial_capital_inr: float

    def summary(self) -> dict[str, float | int | str]:
        nets = [t.net_pnl_inr for t in self.trades]
        gross = sum(t.gross_pnl_inr for t in self.trades)
        charges = sum(t.charges_inr for t in self.trades)
        wins = [n for n in nets if n > 0]
        losses = [n for n in nets if n <= 0]
        daily: dict[date, float] = {}
        for t in self.trades:
            daily[t.trading_date] = daily.get(t.trading_date, 0.0) + t.net_pnl_inr
        equity = np.cumsum([daily[d] for d in sorted(daily)]) if daily else np.array([0.0])
        peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))
        max_dd = float(np.max(peak - np.concatenate([[0.0], equity])))
        net = sum(nets)
        worst_day = min(daily.values()) if daily else 0.0
        daily_vals = np.array(list(daily.values())) if daily else np.array([0.0])
        sharpe = (
            float(daily_vals.mean() / daily_vals.std() * math.sqrt(250))
            if daily_vals.std() > 0
            else 0.0
        )
        return {
            "policy": self.policy,
            "days": self.days,
            "trades": len(self.trades),
            "win_rate_pct": round(100.0 * len(wins) / len(nets), 1) if nets else 0.0,
            "gross_pnl_inr": round(gross),
            "charges_inr": round(charges),
            "net_pnl_inr": round(net),
            "net_roi_pct": round(100.0 * net / self.initial_capital_inr, 2),
            "profit_factor": round(sum(wins) / abs(sum(losses)), 2) if losses else float("inf"),
            "max_drawdown_inr": round(max_dd),
            "max_drawdown_pct": round(100.0 * max_dd / self.initial_capital_inr, 2),
            "worst_day_inr": round(worst_day),
            "sharpe_daily_ann": round(sharpe, 2),
        }


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


class RecordedMarket:
    """Pre-indexed candles + option chain snapshots for fast bar-by-bar simulation."""

    def __init__(self, recording_dir: Path | str) -> None:
        root = Path(recording_dir)
        candles = pd.read_parquet(root / "candles.parquet")
        chains = pd.read_parquet(
            root / "option_chains.parquet",
            columns=[
                "underlying", "timestamp", "expiry", "contract_symbol", "strike",
                "option_type", "ltp", "bid", "ask", "spot_price", "lot_size",
            ],
        )
        self.symbols = sorted(chains["underlying"].unique())
        self.c5: dict[str, pd.DataFrame] = {}
        self.c15: dict[str, pd.DataFrame] = {}
        self.c1h: dict[str, pd.DataFrame] = {}
        for sym in self.symbols:
            for tf, store in (("5m", self.c5), ("15m", self.c15), ("1h", self.c1h)):
                df = (
                    candles[(candles["symbol"] == sym) & (candles["timeframe"] == tf)]
                    .sort_values("timestamp")
                    .set_index("timestamp")[["open", "high", "low", "close"]]
                )
                store[sym] = df
            f = self.c15[sym]
            f["ema_fast"] = _ema(f["close"], 9)
            f["ema_slow"] = _ema(f["close"], 21)
            f["atr"] = _atr(f, 14)
            h = self.c1h[sym]
            h["ema"] = _ema(h["close"], 20)

        chains = chains.sort_values(["underlying", "timestamp", "expiry", "strike"])
        self.chain: dict[tuple[str, pd.Timestamp], pd.DataFrame] = {
            key: grp for key, grp in chains.groupby(["underlying", "timestamp"], sort=False)
        }
        self.quote: dict[tuple[str, pd.Timestamp], tuple[float, float, float]] = {
            (cs, ts): (b, a, ltp)
            for cs, ts, b, a, ltp in zip(
                chains["contract_symbol"].tolist(),
                list(chains["timestamp"]),
                chains["bid"].tolist(),
                chains["ask"].tolist(),
                chains["ltp"].tolist(),
                strict=True,
            )
        }
        self.trading_days: list[date] = sorted(
            {ts.date() for (_, ts) in self.chain.keys()}
        )

    def day_timestamps(self, sym: str, day: date) -> list[pd.Timestamp]:
        df = self.c5[sym]
        return [ts for ts in df.index if ts.date() == day]


def _fill_price(bid: float, ask: float, ltp: float, side: OrderSide, ticks: int) -> float:
    slip = 0.05 * ticks
    if side == OrderSide.BUY:
        px = ask if ask > 0 else ltp
        return round(px + slip, 2)
    px = bid if bid > 0 else ltp
    return round(max(0.05, px - slip), 2)


def _signal(
    mkt: RecordedMarket, sym: str, decision_ts: pd.Timestamp
) -> tuple[PositionDirection, float, float, float] | None:
    """Fixed MTF trend-continuation signal (identical across policies).

    Uses only 15m bars closed at or before ``decision_ts`` and 1h bars closed before it.
    Returns (direction, spot, structural_stop, atr15m) or None.
    """
    f = mkt.c15[sym]
    closed = f[f.index + pd.Timedelta(minutes=15) <= decision_ts]
    if len(closed) < 30:
        return None
    day = decision_ts.date()
    today = closed[closed.index.date == day]
    if len(today) < 1:
        return None
    h = mkt.c1h[sym]
    h_closed = h[h.index + pd.Timedelta(minutes=60) <= decision_ts]
    if h_closed.empty:
        return None
    last = closed.iloc[-1]
    atr = float(last["atr"])
    spot = float(last["close"])
    orb_high = float(today.iloc[0]["high"])
    orb_low = float(today.iloc[0]["low"])
    day_open = float(today.iloc[0]["open"])
    h_last = h_closed.iloc[-1]
    h_bull = h_last["close"] > h_last["ema"]
    h_bear = h_last["close"] < h_last["ema"]
    recent = closed.iloc[-3:]

    bull = (
        last["ema_fast"] > last["ema_slow"]
        and spot > last["ema_slow"]
        and spot > orb_high
        and spot > day_open
        and h_bull
    )
    bear = (
        last["ema_fast"] < last["ema_slow"]
        and spot < last["ema_slow"]
        and spot < orb_low
        and spot < day_open
        and h_bear
    )
    if bull:
        return PositionDirection.BULLISH, spot, float(recent["low"].min()), atr
    if bear:
        return PositionDirection.BEARISH, spot, float(recent["high"].max()), atr
    return None


@dataclass(frozen=True)
class RecordedSignal:
    direction: PositionDirection
    stop: float  # structural underlying invalidation from the signal source


def _atr_at(mkt: RecordedMarket, sym: str, decision_ts: pd.Timestamp) -> float:
    f = mkt.c15[sym]
    closed = f[f.index + pd.Timedelta(minutes=15) <= decision_ts]
    return float(closed["atr"].iloc[-1]) if len(closed) else 0.0


def load_journal_signals(
    sqlite_path: Path | str,
) -> dict[tuple[str, pd.Timestamp], RecordedSignal]:
    """Load entry signals (time, side, structural stop) from a benchmark journal DB."""
    import json
    import sqlite3

    out: dict[tuple[str, pd.Timestamp], RecordedSignal] = {}
    with sqlite3.connect(sqlite_path) as conn:
        for (payload,) in conn.execute("SELECT payload_json FROM active_positions"):
            p = json.loads(payload)
            direction = PositionDirection(p["direction"])
            stop = (
                p.get("invalidation_price_low")
                if direction == PositionDirection.BULLISH
                else p.get("invalidation_price_high")
            )
            if stop is None:
                continue
            ts = pd.Timestamp(p["opened_at"]).tz_convert("Asia/Kolkata")
            out[(p["underlying"], ts)] = RecordedSignal(direction=direction, stop=float(stop))
    return out


def _build_plan(
    mkt: RecordedMarket,
    policy: PolicyConfig,
    sym: str,
    direction: PositionDirection,
    fill_ts: pd.Timestamp,
    stop: float,
    target: float,
) -> TradePlan | None:
    chain = mkt.chain.get((sym, fill_ts))
    if chain is None or chain.empty:
        return None
    spot = float(chain["spot_price"].iloc[0])
    # auto-roll 0DTE: nearest expiry strictly after today
    expiries = sorted(e for e in chain["expiry"].unique() if date.fromisoformat(e) > fill_ts.date())
    if not expiries:
        return None
    exp = expiries[0]
    opt = OptionType.CE if direction == PositionDirection.BULLISH else OptionType.PE
    sub = chain[(chain["expiry"] == exp) & (chain["option_type"] == opt.value)]
    if sub.empty:
        return None
    step = STRIKE_STEP.get(sym, 50.0)
    atm = round(spot / step) * step
    by_strike = {float(r.strike): r for r in sub.itertuples()}
    buy_row = by_strike.get(atm)
    if buy_row is None or buy_row.ask <= 0:
        return None

    def _leg(row, side: OrderSide) -> TradeLeg:
        mid = (row.bid + row.ask) / 2 if row.bid > 0 and row.ask > 0 else row.ltp
        return TradeLeg(
            symbol=row.contract_symbol,
            underlying=sym,
            expiry=date.fromisoformat(exp),
            strike=float(row.strike),
            option_type=opt,
            side=side,
            lot_size=int(row.lot_size),
            reference_price=round(float(mid), 2),
            bid=float(row.bid),
            ask=float(row.ask),
        )

    legs = [_leg(buy_row, OrderSide.BUY)]
    action = TradeAction.BUY_OPTION
    est_risk = None
    est_reward = None
    if policy.structure == "debit_spread":
        width = policy.spread_width_steps.get(sym, 6) * step
        sell_strike = atm + width if opt == OptionType.CE else atm - width
        sell_row = by_strike.get(sell_strike)
        if sell_row is None or sell_row.bid <= 0:
            return None
        legs.append(_leg(sell_row, OrderSide.SELL))
        action = TradeAction.DEBIT_SPREAD
    else:
        # delta-adjusted premium risk/reward from underlying stop/target (ATM delta ~0.5)
        prem = legs[0].reference_price
        est_risk = max(0.05, min(prem, 0.55 * abs(spot - stop)))
        est_reward = max(0.0, 0.5 * abs(target - spot))

    return TradePlan(
        plan_id=f"{sym}-{fill_ts.strftime('%Y%m%d%H%M')}",
        underlying=sym,
        sector="INDEX",
        is_index=True,
        action=action,
        direction=direction,
        legs=legs,
        invalidation_price_low=stop if direction == PositionDirection.BULLISH else None,
        invalidation_price_high=stop if direction == PositionDirection.BEARISH else None,
        target_underlying_price=target,
        estimated_risk_per_unit=est_risk,
        estimated_reward_per_unit=est_reward,
        estimated_margin_per_lot_inr=MARGIN_PER_LOT.get(sym, 50_000.0),
    )


def _close_lots(
    mkt: RecordedMarket, tr: _OpenTrade, ts: pd.Timestamp, lots: int, ticks: int
) -> bool:
    """Close `lots` of every leg at chain snapshot `ts`. Returns False if quotes missing."""
    quotes = [mkt.quote.get((leg.symbol, ts)) for leg in tr.pos.legs]
    if any(q is None for q in quotes):
        return False
    for leg, q in zip(tr.pos.legs, quotes, strict=True):
        bid, ask, ltp = q  # type: ignore[misc]
        exit_side = OrderSide.SELL if leg.side == OrderSide.BUY else OrderSide.BUY
        px = _fill_price(bid, ask, ltp, exit_side, ticks)
        qty = leg.lot_size * leg.ratio * lots
        sign = 1.0 if leg.side == OrderSide.BUY else -1.0
        tr.gross_pnl += sign * (px - leg.avg_entry_price) * qty
        tr.charges += compute_leg_charges_inr(exit_side, px, qty)
    tr.lots_open -= lots
    return True


def run_backtest(
    mkt: RecordedMarket,
    app_cfg: AppConfig,
    policy: PolicyConfig,
    days: list[date] | None = None,
    signals: dict[tuple[str, pd.Timestamp], RecordedSignal] | None = None,
) -> BacktestResult:
    """Simulate ``policy``. With ``signals`` the fixed internal signal is replaced by a
    recorded signal stream keyed by (underlying, decision bar close time)."""
    gate = RiskGate(policy.risk, app_cfg.collateral, app_cfg.execution)
    col_total = app_cfg.upstox.paper_collateral_inr
    initial_capital = app_cfg.upstox.paper_cash_inr + col_total * (
        1.0 - app_cfg.collateral.haircut_pct
    )
    sq_h, sq_m = (int(x) for x in policy.risk.auto_squareoff_ist.split(":"))
    squareoff = time(sq_h, sq_m)
    sim_days = days or mkt.trading_days
    records: list[TradeRecord] = []

    for day in sim_days:
        state = DailyRiskState(trading_date=day)
        open_trades: dict[str, _OpenTrade] = {}
        ts_by_sym = {s: mkt.day_timestamps(s, day) for s in mkt.symbols}
        all_ts = sorted({ts for v in ts_by_sym.values() for ts in v})
        if not all_ts:
            continue

        for ts in all_ts:
            bar_close = ts + pd.Timedelta(minutes=5)
            next_ts = ts + pd.Timedelta(minutes=5)

            # ---- manage open trades on this bar's underlying close ----
            for sym, tr in list(open_trades.items()):
                c5 = mkt.c5[sym]
                if ts not in c5.index:
                    continue
                spot = float(c5.at[ts, "close"])
                bull = tr.pos.direction == PositionDirection.BULLISH
                fav = (spot - tr.entry_spot) if bull else (tr.entry_spot - spot)
                r_now = fav / tr.risk_pts if tr.risk_pts > 0 else 0.0
                tr.best = max(tr.best, spot) if bull else min(tr.best, spot)
                ex = policy.exit

                reason = ""
                if (bull and spot <= tr.stop) or (not bull and spot >= tr.stop):
                    reason = "TRAIL_STOP" if tr.partial_done else "STOP"
                elif r_now >= ex.target_r:
                    reason = "TARGET"
                elif bar_close.timetz().replace(tzinfo=None) >= squareoff:
                    reason = "EOD"

                if not reason:
                    if ex.breakeven_at_r is not None and r_now >= ex.breakeven_at_r:
                        tr.stop = max(tr.stop, tr.entry_spot) if bull else min(
                            tr.stop, tr.entry_spot
                        )
                    if (
                        ex.partial_at_r is not None
                        and not tr.partial_done
                        and r_now >= ex.partial_at_r
                    ):
                        book = max(1, int(round(tr.lots_open * ex.partial_fraction)))
                        if book < tr.lots_open and _close_lots(
                            mkt, tr, next_ts, book, policy.slippage_ticks
                        ):
                            tr.partial_done = True
                            tr.stop = max(tr.stop, tr.entry_spot) if bull else min(
                                tr.stop, tr.entry_spot
                            )
                        elif book >= tr.lots_open:
                            tr.partial_done = True
                            tr.stop = max(tr.stop, tr.entry_spot) if bull else min(
                                tr.stop, tr.entry_spot
                            )
                    if tr.partial_done and ex.trail_atr_mult is not None:
                        trail = (
                            tr.best - ex.trail_atr_mult * tr.atr
                            if bull
                            else tr.best + ex.trail_atr_mult * tr.atr
                        )
                        tr.stop = max(tr.stop, trail) if bull else min(tr.stop, trail)
                    continue

                exit_ts = next_ts if (sym, next_ts) in mkt.chain else ts
                if not _close_lots(mkt, tr, exit_ts, tr.lots_open, policy.slippage_ticks):
                    _close_lots(mkt, tr, ts, tr.lots_open, policy.slippage_ticks)
                net = tr.gross_pnl - tr.charges
                tr.pos.status = "CLOSED"
                state = gate.record_trade_closed(
                    state,
                    symbol=sym,
                    pnl_inr=net,
                    hit_stop_loss=(reason == "STOP"),
                    closed_at=bar_close.to_pydatetime(),
                    total_effective_capital_inr=initial_capital,
                )
                records.append(
                    TradeRecord(
                        trading_date=day,
                        underlying=sym,
                        direction=tr.pos.direction.value,
                        action=tr.pos.action.value,
                        entry_time=tr.pos.opened_at,
                        exit_time=bar_close.to_pydatetime(),
                        lots=tr.pos.lots,
                        gross_pnl_inr=round(tr.gross_pnl, 2),
                        charges_inr=round(tr.charges, 2),
                        exit_reason=reason,
                    )
                )
                del open_trades[sym]

            # ---- decision cycle on the configured cadence ----
            mins = bar_close.hour * 60 + bar_close.minute
            if signals is None and mins % policy.decision_minutes != 0:
                continue
            for sym in mkt.symbols:
                if sym in open_trades:
                    continue
                if signals is not None:
                    rec = signals.get((sym, bar_close))
                    if rec is None or ts not in mkt.c5[sym].index:
                        continue
                    spot = float(mkt.c5[sym].at[ts, "close"])
                    atr = _atr_at(mkt, sym, bar_close)
                    direction, swing = rec.direction, rec.stop
                    bad_side = (
                        swing >= spot if direction == PositionDirection.BULLISH else swing <= spot
                    )
                    if bad_side or atr <= 0:
                        continue
                    sig_offset = 0.0
                else:
                    sig = _signal(mkt, sym, bar_close)
                    if sig is None:
                        continue
                    direction, spot, swing, atr = sig
                    sig_offset = 0.1 * atr
                min_dist = policy.stop_atr_mult * atr
                if direction == PositionDirection.BULLISH:
                    stop = min(swing - sig_offset, spot - min_dist)
                    risk_pts = spot - stop
                    target = spot + policy.exit.target_r * risk_pts
                else:
                    stop = max(swing + sig_offset, spot + min_dist)
                    risk_pts = stop - spot
                    target = spot - policy.exit.target_r * risk_pts
                if (sym, next_ts) not in mkt.chain:
                    continue
                plan = _build_plan(mkt, policy, sym, direction, next_ts, stop, target)
                if plan is None:
                    continue
                used_margin = sum(t.pos.margin_used_inr for t in open_trades.values())
                account = AccountMarginSnapshot(
                    timestamp=bar_close.to_pydatetime(),
                    cash_balance_inr=app_cfg.upstox.paper_cash_inr,
                    liquidbees_value_inr=col_total * app_cfg.collateral.liquidbees_pct,
                    niftybees_value_inr=col_total * app_cfg.collateral.niftybees_pct,
                    utilized_margin_inr=used_margin,
                )
                verdict = gate.evaluate_entry(
                    plan=plan,
                    account=account,
                    state=state,
                    active_positions=[t.pos for t in open_trades.values()],
                    now_ist=bar_close.to_pydatetime(),
                )
                if not verdict.approved:
                    continue
                lots = verdict.approved_lots
                pos_legs: list[PositionLeg] = []
                charges = 0.0
                ok = True
                for leg in plan.legs:
                    q = mkt.quote.get((leg.symbol, next_ts))
                    if q is None:
                        ok = False
                        break
                    px = _fill_price(q[0], q[1], q[2], leg.side, policy.slippage_ticks)
                    qty = leg.lot_size * leg.ratio * lots
                    charges += compute_leg_charges_inr(leg.side, px, qty)
                    pos_legs.append(
                        PositionLeg(
                            symbol=leg.symbol,
                            underlying=sym,
                            expiry=leg.expiry,
                            strike=leg.strike,
                            option_type=leg.option_type,
                            side=leg.side,
                            lot_size=leg.lot_size,
                            lots=lots,
                            avg_entry_price=px,
                        )
                    )
                if not ok:
                    continue
                pos = ActivePosition(
                    position_id=f"POS-{plan.plan_id}",
                    plan_id=plan.plan_id,
                    underlying=sym,
                    sector="INDEX",
                    is_index=True,
                    action=plan.action,
                    direction=direction,
                    lots=lots,
                    legs=pos_legs,
                    invalidation_price_low=plan.invalidation_price_low,
                    invalidation_price_high=plan.invalidation_price_high,
                    target_underlying_price=target,
                    max_loss_cap_inr=max(1.0, verdict.max_loss_cap_inr),
                    margin_used_inr=verdict.estimated_margin_inr,
                    opened_at=bar_close.to_pydatetime(),
                )
                open_trades[sym] = _OpenTrade(
                    pos=pos,
                    entry_spot=spot,
                    risk_pts=risk_pts,
                    stop=stop,
                    target=target,
                    atr=atr,
                    best=spot,
                    lots_open=lots,
                    charges=charges,
                )

    return BacktestResult(
        policy=policy.name,
        days=len(sim_days),
        trades=records,
        initial_capital_inr=initial_capital,
    )


def policy_from_app_config(name: str, cfg: AppConfig, **overrides) -> PolicyConfig:
    """Build a PolicyConfig whose RiskConfig mirrors the live settings.yaml."""
    base = PolicyConfig(name=name, risk=cfg.risk)
    return replace(base, **overrides)
