"""Backtest engine for the deterministic multi-regime playbook (``ai_automator.strategies``).

Zero-lookahead by construction: decisions at a bar close only see bars that have closed and
option-chain snapshots whose price already existed; fills happen ``fill_latency_min`` later at
the next available snapshot (buy at ask / sell at bid +/- slippage), with NSE charges on every
fill and every entry sized and gated by the real ``RiskGate``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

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
from ai_automator.market_calendar import TradingCalendar, nse_calendar
from ai_automator.models import OptionType
from ai_automator.risk.gate import RiskGate
from ai_automator.strategies.features import MarketContext, build_context, infer_strike_step
from ai_automator.strategies.playbook import (
    DayMemory,
    EventWindow,
    PlaybookParams,
    TradeIntent,
    generate_intents,
    ladder_blocked,
)

TF_MIN = {"5m": 5, "15m": 15, "1h": 60}
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX"}


class PlaybookMarket:
    """Recorded session indexed for fast closed-bar slicing and snapshot lookups."""

    def __init__(self, recording_dir: Path | str, symbols: list[str] | None = None) -> None:
        root = Path(recording_dir)
        candles = pd.read_parquet(root / "candles.parquet")
        chains = pd.read_parquet(
            root / "option_chains.parquet",
            columns=[
                "underlying",
                "timestamp",
                "expiry",
                "contract_symbol",
                "strike",
                "option_type",
                "ltp",
                "bid",
                "ask",
                "oi",
                "iv",
                "spot_price",
                "lot_size",
            ],
        )
        if symbols:
            candles = candles[candles["symbol"].isin(symbols)]
            chains = chains[chains["underlying"].isin(symbols)]
        self.symbols = sorted(chains["underlying"].unique())
        self.frames: dict[tuple[str, str], pd.DataFrame] = {}
        self.close_ns: dict[tuple[str, str], np.ndarray] = {}
        for sym in self.symbols:
            for tf in ("5m", "15m", "1h", "1d"):
                df = (
                    candles[(candles["symbol"] == sym) & (candles["timeframe"] == tf)]
                    .sort_values("timestamp")
                    .set_index("timestamp")[["open", "high", "low", "close"]]
                )
                self.frames[(sym, tf)] = df
                if tf in TF_MIN:
                    closes = df.index + pd.Timedelta(minutes=TF_MIN[tf])
                    self.close_ns[(sym, tf)] = closes.as_unit("ns").asi8

        shift = self._detect_snapshot_shift(chains, candles)
        chains = chains.copy()
        chains["snap"] = chains["timestamp"] + shift
        self.snapshot_shift = shift
        chains = chains.sort_values(["underlying", "snap", "expiry", "option_type", "strike"])
        chains = chains.reset_index(drop=True)
        self._chains = chains
        # (underlying, snapshot) -> row slice into one sorted frame (no per-snapshot copies)
        keys = (
            chains["underlying"].astype(str)
            + "|"
            + chains["snap"].dt.as_unit("ns").astype("int64").astype(str)
        )
        change = keys.ne(keys.shift()).to_numpy()
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], len(chains))
        self._slices: dict[tuple[str, int], tuple[int, int]] = {}
        snaps_by_sym: dict[str, list[int]] = {}
        unders = chains["underlying"].to_numpy()
        snap_ns = chains["snap"].dt.as_unit("ns").astype("int64").to_numpy()
        for a, b in zip(starts, ends, strict=True):
            key = (str(unders[a]), int(snap_ns[a]))
            self._slices[key] = (int(a), int(b))
            snaps_by_sym.setdefault(key[0], []).append(key[1])
        self.snaps: dict[str, np.ndarray] = {
            s_: np.array(sorted(v), dtype=np.int64) for s_, v in snaps_by_sym.items()
        }
        # keyed by (contract, snapshot epoch-ns): int keys keep a 24-symbol book in memory
        self.quote: dict[tuple[str, int], tuple[float, float, float]] = {
            (cs, t): (b, a, lt)
            for cs, t, b, a, lt in zip(
                chains["contract_symbol"].tolist(),
                chains["snap"].dt.as_unit("ns").astype("int64").tolist(),
                chains["bid"].tolist(),
                chains["ask"].tolist(),
                chains["ltp"].tolist(),
                strict=True,
            )
        }
        self.lot_size = {
            s: int(chains.loc[chains["underlying"] == s, "lot_size"].iloc[0]) for s in self.symbols
        }
        days = sorted(set(chains["snap"].dt.date))
        self.trading_days: list[date] = days

    @staticmethod
    def _detect_snapshot_shift(chains: pd.DataFrame, candles: pd.DataFrame) -> pd.Timedelta:
        uniq = pd.Series(sorted(chains["timestamp"].unique()))
        if len(uniq) < 3:
            return pd.Timedelta(0)
        interval = uniq.diff().dropna().mode().iloc[0]
        tf = next((k for k, v in TF_MIN.items() if pd.Timedelta(minutes=v) == interval), None)
        if tf is None:
            return pd.Timedelta(0)
        sym = chains["underlying"].iloc[0]
        spots = chains[chains["underlying"] == sym].groupby("timestamp")["spot_price"].first()
        bars = candles[(candles["symbol"] == sym) & (candles["timeframe"] == tf)].set_index(
            "timestamp"
        )["close"]
        j = pd.concat([spots, bars], axis=1, join="inner").dropna()
        if len(j) >= 3 and ((j.iloc[:, 0] - j.iloc[:, 1]).abs() <= 0.01).mean() >= 0.9:
            return pd.Timedelta(interval)
        return pd.Timedelta(0)

    def chain_at(self, sym: str, snap: pd.Timestamp) -> pd.DataFrame | None:
        sl = self._slices.get((sym, snap.value))
        return None if sl is None else self._chains.iloc[sl[0] : sl[1]]

    def closed(self, sym: str, tf: str, now: pd.Timestamp, tail: int | None = None) -> pd.DataFrame:
        df = self.frames[(sym, tf)]
        if tf == "1d":
            out = df[df.index.date < now.date()]
        else:
            n = int(np.searchsorted(self.close_ns[(sym, tf)], now.value, side="right"))
            out = df.iloc[:n]
        return out.tail(tail) if tail else out

    def snapshot_at_or_before(self, sym: str, now: pd.Timestamp) -> pd.Timestamp | None:
        arr = self.snaps[sym]
        i = int(np.searchsorted(arr, now.value, side="right")) - 1
        if i < 0:
            return None
        t = pd.Timestamp(arr[i], tz="UTC").tz_convert(now.tz)
        return t if t.date() == now.date() else None

    def snapshot_at_or_after(self, sym: str, when: pd.Timestamp) -> pd.Timestamp | None:
        arr = self.snaps[sym]
        i = int(np.searchsorted(arr, when.value, side="left"))
        if i >= len(arr):
            return None
        t = pd.Timestamp(arr[i], tz="UTC").tz_convert(when.tz)
        return t if t.date() == when.date() else None

    def day_change_pct(self, sym: str, now: pd.Timestamp) -> float | None:
        if (sym, "5m") not in self.frames:
            return None
        bars = self.closed(sym, "5m", now, 1)
        prior = self.closed(sym, "1d", now)
        if bars.empty or prior.empty or bars.index[-1].date() != now.date():
            return None
        prev = float(prior["close"].iloc[-1])
        return (float(bars["close"].iloc[-1]) - prev) / prev * 100.0 if prev else None

    def context(self, sym: str, now: pd.Timestamp) -> MarketContext | None:
        snap = self.snapshot_at_or_before(sym, now)
        chain = self.chain_at(sym, snap) if snap is not None else None
        is_index = sym in INDEX_SYMBOLS
        return build_context(
            sym,
            now.to_pydatetime(),
            self.closed(sym, "5m", now, 400),
            self.closed(sym, "15m", now, 400),
            self.closed(sym, "1h", now, 200),
            self.closed(sym, "1d", now, 300),
            chain,
            is_index=is_index,
            benchmark_change_pct=None if is_index else self.day_change_pct("NIFTY", now),
        )

    def day_bar_closes(self, sym: str, day: date) -> list[pd.Timestamp]:
        df = self.frames[(sym, "5m")]
        idx = df.index[df.index.date == day]
        return list(idx + pd.Timedelta(minutes=5))


@dataclass(frozen=True)
class EngineConfig:
    name: str
    risk: RiskConfig
    params: PlaybookParams = field(default_factory=PlaybookParams)
    decision_minutes: int = 15
    fill_latency_min: int = 5
    slippage_ticks: int = 1
    partial_at_r: float | None = None  # mirror AdvisoryTracker 60% trail alert if set
    # Stress test: fire credit-structure stops intraday like the live tracker
    # (backtest/intraday_stops.py). None = twice-daily checks only; "model" | "worst".
    intraday_stops: str | None = None
    # "signal": fill at the decision snapshot (+latency), the historical default; on daily data
    # that is the same bhavcopy close the signal was computed from. "next_open": contracts and
    # lots are fixed at the decision, filled at the next session's first snapshot (no fill on
    # a print the decision already saw; adds overnight gap risk to every entry).
    entry_fill: str = "signal"
    # Mirror the live gate inputs: sizing capital reduced by realized net losses and open
    # mark-to-market losses, open losses in the daily drawdown check, selected-leg OI floor.
    live_parity: bool = True
    # Premium take-profit at the 09:15 snapshot. On daily data that snapshot is each option's
    # bhavcopy OPEN, a single (often late, odd-lot) first trade: targets fired when that print
    # happened to be cheap and filled at it, an optimistic selection bias (2026-12-02 review:
    # -3 to -7 %/yr when removed). Off: premium targets are judged at the 15:15 close only;
    # stops, time exits and the expiry-day flatten at the open are unchanged. Live still takes
    # profit intraday on real bid/ask.
    open_premium_targets: bool = False
    # Premium STOPs (credit and debit) at the 09:15 snapshot, i.e. on each option's single
    # bhavcopy OPEN print. On by default (pessimistic for liquid weeklies); thin far-month legs
    # (calendars, 45-DTE condors) print odd opens that fire and fill stops no live quote would.
    open_premium_stops: bool = True
    # Research: per-symbol override of liquidity.max_bid_ask_spread_pct for the live-parity
    # leg check, e.g. (("FINNIFTY", 2.5),) when those legs are priced with a wider modelled
    # spread. Empty (default) = the config cap for every symbol.
    spread_cap_pct_by_symbol: tuple[tuple[str, float], ...] = ()


@dataclass
class PlaybookTrade:
    trading_date: date
    underlying: str
    strategy: str
    direction: str
    structure: str
    entry_time: datetime
    exit_time: datetime | None
    lots: int
    entry_credit_or_debit: float
    gross_pnl_inr: float
    charges_inr: float
    exit_reason: str
    reason: str = ""
    blocked_by: list[str] = field(default_factory=list)
    features: dict = field(default_factory=dict)
    holding: str = "intraday"
    entry_date: date | None = None
    # (side, option type, strike, expiry ISO, entry fill) per leg, for live comparisons
    legs: list[tuple[str, str, float, str, float]] = field(default_factory=list)

    @property
    def net_pnl_inr(self) -> float:
        return self.gross_pnl_inr - self.charges_inr


@dataclass
class _Open:
    intent: TradeIntent
    pos: ActivePosition
    stop_low: float | None
    stop_high: float | None
    target: float | None
    lots_open: int
    net_entry: float  # per-unit: debit (>0) or -credit (<0)
    gross: float = 0.0
    charges: float = 0.0
    partial_done: bool = False
    entry_spot: float = 0.0
    features: dict = field(default_factory=dict)
    last_q: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    entry_day: date | None = None
    last_mtm: float = 0.0  # net liquidation P&L at the last mark (carried when unquoted)

    @property
    def expiry(self) -> date:
        """The nearest leg expiry (a calendar's sold leg) drives the time exits."""
        return min(leg.expiry for leg in self.pos.legs)


def _fill(q: tuple[float, float, float], side: OrderSide, ticks: int) -> float:
    bid, ask, ltp = q
    slip = 0.05 * ticks
    if side == OrderSide.BUY:
        return round((ask if ask > 0 else ltp) + slip, 2)
    return round(max(0.05, (bid if bid > 0 else ltp) - slip), 2)


def _pick(rows: pd.DataFrame, strike: float, direction: int) -> pd.Series | None:
    """Exact strike, else the nearest available strike further in `direction` (+1 up/-1 down),
    else the farthest available toward it."""
    exact = rows[rows["strike"] == strike]
    if not exact.empty:
        return exact.iloc[0]
    if direction > 0:
        beyond = rows[rows["strike"] > strike]
        if not beyond.empty:
            return beyond.iloc[0]
        return rows.iloc[-1] if not rows.empty else None
    beyond = rows[rows["strike"] < strike]
    if not beyond.empty:
        return beyond.iloc[-1]
    return rows.iloc[0] if not rows.empty else None


def _opt_delta(row: pd.Series) -> float | None:
    val = row.get("delta") if hasattr(row, "get") else None
    try:
        out = float(val) if val is not None else None
    except (TypeError, ValueError):
        return None
    return out if out is not None and math.isfinite(out) else None


# A two-leg vertical can't be worth more than its width or (nearly) nothing: quotes implying
# that are bad prints (2026-12-02 review: a FINNIFTY condor sold for 192 on a 200-wide wing,
# a FINNIFTY put spread bought for 0.60 on a 100-wide spread and booked as a 23R winner).
MAX_CREDIT_OF_WIDTH = 0.95
MIN_DEBIT_OF_WIDTH = 0.05


def _quotes_sane(legs: list[TradeLeg], credit: bool) -> bool:
    """False when a vertical's mid prices imply a credit >= 95% of the widest wing (or no
    credit at all) on a credit structure, or a debit <= 5% of the width on a debit spread."""
    widths = []
    for ot in {lg.option_type for lg in legs}:
        ks = [lg.strike for lg in legs if lg.option_type == ot]
        if len(ks) == 2:
            widths.append(abs(ks[0] - ks[1]))
    if not widths or max(widths) <= 0:
        return True
    width = max(widths)
    net = sum(
        lg.reference_price if lg.side == OrderSide.SELL else -lg.reference_price for lg in legs
    )
    if credit:
        return 0 < net < MAX_CREDIT_OF_WIDTH * width
    return -net > MIN_DEBIT_OF_WIDTH * width


def build_plan_from_intent(
    intent: TradeIntent, chain: pd.DataFrame, fill_time: pd.Timestamp
) -> TradePlan | None:
    """Map a playbook intent to concrete legs on a chain snapshot."""
    today = fill_time.date()
    exps = sorted(e for e in chain["expiry"].unique() if date.fromisoformat(str(e)[:10]) > today)
    if intent.min_expiry_dte > 0:
        exps = [
            e
            for e in exps
            if (date.fromisoformat(str(e)[:10]) - today).days >= intent.min_expiry_dte
        ]
    if not exps:
        return None
    exp = exps[0]
    sub = chain[chain["expiry"] == exp]
    step = infer_strike_step(sub["strike"])
    spot = float(sub["spot_price"].iloc[0])
    ce = sub[(sub["option_type"] == "CE") & (sub["bid"] > 0) & (sub["ask"] > 0)].sort_values(
        "strike"
    )
    pe = sub[(sub["option_type"] == "PE") & (sub["bid"] > 0) & (sub["ask"] > 0)].sort_values(
        "strike"
    )
    atm = round(spot / step) * step

    def leg(row: pd.Series, side: OrderSide, ot: OptionType, on: object = None) -> TradeLeg:
        return TradeLeg(
            symbol=str(row["contract_symbol"]),
            underlying=intent.underlying,
            expiry=date.fromisoformat(str(exp if on is None else on)[:10]),
            strike=float(row["strike"]),
            option_type=ot,
            side=side,
            lot_size=int(row["lot_size"]),
            reference_price=round((float(row["bid"]) + float(row["ask"])) / 2, 2),
            bid=float(row["bid"]),
            ask=float(row["ask"]),
            delta=_opt_delta(row),
        )

    legs: list[TradeLeg] = []
    est_reward: float | None = None
    naked_risk: float | None = None
    if intent.structure == "debit_spread":
        if intent.direction == PositionDirection.BULLISH:
            b = _pick(ce, atm, +1)
            s = _pick(ce, atm + intent.width_steps * step, -1)
            if b is None or s is None or s["strike"] <= b["strike"]:
                return None
            legs = [leg(b, OrderSide.BUY, OptionType.CE), leg(s, OrderSide.SELL, OptionType.CE)]
        else:
            b = _pick(pe, atm, -1)
            s = _pick(pe, atm - intent.width_steps * step, +1)
            if b is None or s is None or s["strike"] >= b["strike"]:
                return None
            legs = [leg(b, OrderSide.BUY, OptionType.PE), leg(s, OrderSide.SELL, OptionType.PE)]
        action = TradeAction.DEBIT_SPREAD
    elif intent.structure in {"iron_condor", "credit_spread"}:
        wing = intent.width_steps * step
        if intent.short_call is not None:
            sc = _pick(ce, intent.short_call, +1)
            if sc is None or sc["strike"] <= spot:
                return None
            lc = _pick(ce, float(sc["strike"]) + wing, -1)
            if lc is None or lc["strike"] <= sc["strike"]:
                return None
            legs += [leg(lc, OrderSide.BUY, OptionType.CE), leg(sc, OrderSide.SELL, OptionType.CE)]
        if intent.short_put is not None:
            sp = _pick(pe, intent.short_put, -1)
            if sp is None or sp["strike"] >= spot:
                return None
            lp = _pick(pe, float(sp["strike"]) - wing, +1)
            if lp is None or lp["strike"] >= sp["strike"]:
                return None
            legs += [leg(lp, OrderSide.BUY, OptionType.PE), leg(sp, OrderSide.SELL, OptionType.PE)]
        if not legs:
            return None
        action = TradeAction.IRON_CONDOR if len(legs) == 4 else TradeAction.CREDIT_SPREAD
    elif intent.structure == "short_strangle":
        # naked: sell the CE and PE at the intent's strikes, no wings
        if intent.short_call is None or intent.short_put is None:
            return None
        sc = _pick(ce, intent.short_call, +1)
        sp = _pick(pe, intent.short_put, -1)
        if sc is None or sp is None or sc["strike"] <= spot or sp["strike"] >= spot:
            return None
        legs = [leg(sc, OrderSide.SELL, OptionType.CE), leg(sp, OrderSide.SELL, OptionType.PE)]
        credit = sum(lg.bid for lg in legs)
        if credit <= 0 or intent.premium_stop_mult is None:
            return None
        naked_risk = intent.premium_stop_mult * credit
        action = TradeAction.STRANGLE
    elif intent.structure == "calendar":
        cal = _calendar_legs(intent, chain, exps, exp, ce, pe, spot, today, leg)
        if cal is None:
            return None
        legs, est_reward = cal
        action = TradeAction.CALENDAR
    else:
        return None
    if intent.structure != "calendar" and not _quotes_sane(
        legs, credit=intent.structure != "debit_spread"
    ):
        return None

    is_index = intent.underlying in INDEX_SYMBOLS
    return TradePlan(
        plan_id=f"{intent.underlying}-{intent.strategy}-{fill_time.strftime('%Y%m%d%H%M')}",
        underlying=intent.underlying,
        sector="INDEX" if is_index else intent.underlying,
        is_index=is_index,
        action=action,
        direction=intent.direction,
        legs=legs,
        invalidation_price_low=intent.stop_low,
        invalidation_price_high=intent.stop_high,
        target_underlying_price=intent.target,
        estimated_margin_per_lot_inr=(
            NAKED_MARGIN_PCT * spot * legs[0].lot_size
            if naked_risk is not None
            else (45_000.0 if is_index else 60_000.0)
        ),
        position_size_scale=max(0.25, min(1.0, intent.size_scale)),
        thesis=f"{intent.strategy}: {intent.reason}",
        estimated_reward_per_unit=est_reward,
        strategy=intent.strategy,
        naked_risk_per_unit=naked_risk,
        lots_cap=max(1, min(50, getattr(intent, "lots_cap", 50))),
    )


# naked short strangle margin per lot as a share of notional (SPAN + ELM, about INR 2L for one
# NIFTY lot in 2026); the gate checks it against collateral headroom
NAKED_MARGIN_PCT = 0.12


def _calendar_legs(intent, chain, exps, exp, ce, pe, spot, today, leg):
    """Sell ``exp`` and buy the first expiry >= ``intent.long_expiry_dte`` at the same strike.

    Returns (legs, estimated reward per unit) or None. The reward is the calendar's value at
    the sold expiry with spot pinned at the strike (the far leg priced at its own entry IV)
    minus the debit: its best case, which the gate's R:R and charges checks need."""
    from ai_automator.backtest.daily_market import bs_price, implied_vol

    fars = [
        e
        for e in exps
        if str(e) > str(exp)
        and (date.fromisoformat(str(e)[:10]) - today).days >= intent.long_expiry_dte
    ]
    if not fars:
        return None
    far = fars[0]
    call = intent.short_call is not None
    k = intent.short_call if call else intent.short_put
    if k is None:
        return None
    ot = OptionType.CE if call else OptionType.PE
    near_rows = ce if call else pe
    fsub = chain[(chain["expiry"] == far) & (chain["option_type"] == ot.value)]
    far_rows = fsub[(fsub["bid"] > 0) & (fsub["ask"] > 0)].sort_values("strike")
    common = sorted(set(near_rows["strike"]) & set(far_rows["strike"]), key=lambda x: abs(x - k))
    if not common:
        return None
    strike = common[0]
    n = near_rows[near_rows["strike"] == strike].iloc[0]
    f = far_rows[far_rows["strike"] == strike].iloc[0]
    if int(n["lot_size"]) != int(f["lot_size"]):
        return None
    sell = leg(n, OrderSide.SELL, ot)
    buy = leg(f, OrderSide.BUY, ot, far)
    debit = buy.reference_price - sell.reference_price
    if debit <= 0 or debit >= buy.reference_price:  # no time value bought, or a bad print
        return None
    near_d = date.fromisoformat(str(exp)[:10])
    far_d = date.fromisoformat(str(far)[:10])
    iv = implied_vol(buy.reference_price, spot, strike, (far_d - today).days / 365.0, call)
    if iv is None:
        return None
    pinned = bs_price(strike, strike, (far_d - near_d).days / 365.0, iv / 100.0, call)
    return [buy, sell], max(0.0, round(pinned - debit, 2))


def _relabelled_quote(
    mkt: PlaybookMarket, symbol: str, snap: pd.Timestamp
) -> tuple[float, float, float] | None:
    """NSE moves the expiry date of listed contracts when the expiry weekday changes (BANKNIFTY
    monthlies on 2025-01-01, Wed -> Thu; on 2025-08-01, Thu -> Tue: 2025-09-25 became
    2025-09-30). The daily data then lists the held contract under the new date. Look for the
    same strike and type within 5 days of the old expiry (weeklies are 7 days apart)."""
    parts = symbol.split("|")
    if len(parts) != 4:
        return None
    try:
        old = date.fromisoformat(parts[1])
    except ValueError:
        return None
    for dd in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
        moved = "|".join([parts[0], (old + timedelta(days=dd)).isoformat(), parts[2], parts[3]])
        q = mkt.quote.get((moved, snap.value))
        if q is not None:
            return q
    return None


def _leg_quote(
    mkt: PlaybookMarket, o: _Open, symbol: str, snap: pd.Timestamp | None
) -> tuple[float, float, float] | None:
    q = mkt.quote.get((symbol, snap.value)) if snap is not None else None
    if q is None and snap is not None:
        q = _relabelled_quote(mkt, symbol, snap)
    if q is not None:
        o.last_q[symbol] = q
        return q
    # The contract left the recorded strike window (daily data keeps strikes within 15% of
    # spot), e.g. after a crash. A last quote from another day mixes days across legs and
    # produced spreads worth far more than their width (NIFTY 10500/10400 PE, March 2020:
    # +INR 1.72 L on a 100-point spread). That far from spot an option is worth about its
    # intrinsic value at today's spot.
    leg = next((x for x in o.pos.legs if x.symbol == symbol), None)
    bars = mkt.closed(o.pos.underlying, "5m", snap, 1) if snap is not None else None
    if (
        leg is not None
        and bars is not None
        and not bars.empty
        and bars.index[-1].date() == snap.date()
    ):
        spot = float(bars["close"].iloc[-1])
        k = float(leg.strike)
        val = max(0.0, spot - k) if leg.option_type == OptionType.CE else max(0.0, k - spot)
        hs = (
            mkt.leg_half_spread(o.pos.underlying, val, False)
            if hasattr(mkt, "leg_half_spread")
            else 0.05
        )
        return (max(0.05, val - hs), max(0.05, val) + hs, val)
    return o.last_q.get(symbol)


def _mark_cost_to_close(mkt: PlaybookMarket, o: _Open, snap: pd.Timestamp) -> float | None:
    """Per-unit signed value to close now (bid/ask aware): +ve receives, -ve pays."""
    total = 0.0
    for leg in o.pos.legs:
        q = _leg_quote(mkt, o, leg.symbol, snap)
        if q is None:
            return None
        if leg.side == OrderSide.BUY:
            total += _fill(q, OrderSide.SELL, 0)
        else:
            total -= _fill(q, OrderSide.BUY, 0)
    return total


def _close_at(mkt, o: _Open, sym: str, prices: dict[str, tuple[float, bool]], ticks: int) -> None:
    """Close every open lot at given per-leg mids (intraday stress exits), bid/ask aware."""
    for leg in o.pos.legs:
        mid, traded = prices[leg.symbol]
        hs = mkt.leg_half_spread(sym, mid, traded)
        xside = OrderSide.SELL if leg.side == OrderSide.BUY else OrderSide.BUY
        slip = 0.05 * ticks
        px = max(0.05, mid - hs - slip) if xside == OrderSide.SELL else mid + hs + slip
        qty = leg.lot_size * leg.ratio * o.lots_open
        sign = 1.0 if leg.side == OrderSide.BUY else -1.0
        o.gross += sign * (px - leg.avg_entry_price) * qty
        o.charges += compute_leg_charges_inr(xside, px, qty)
    o.lots_open = 0


def _close(mkt: PlaybookMarket, o: _Open, snap: pd.Timestamp | None, lots: int, ticks: int) -> bool:
    quotes = [_leg_quote(mkt, o, leg.symbol, snap) for leg in o.pos.legs]
    if any(q is None for q in quotes) or lots <= 0:
        return False
    for leg, q in zip(o.pos.legs, quotes, strict=True):
        xside = OrderSide.SELL if leg.side == OrderSide.BUY else OrderSide.BUY
        px = _fill(q, xside, ticks)  # type: ignore[arg-type]
        qty = leg.lot_size * leg.ratio * lots
        sign = 1.0 if leg.side == OrderSide.BUY else -1.0
        o.gross += sign * (px - leg.avg_entry_price) * qty
        o.charges += compute_leg_charges_inr(xside, px, qty)
    o.lots_open -= lots
    return True


def _mark_net(mkt: PlaybookMarket, o: _Open, snap: pd.Timestamp | None) -> float:
    """Net P&L if every open lot were closed at this snapshot's bid/ask (entry charges paid,
    exit charges estimated, no slippage). A leg without any quote carries the last mark."""
    total = o.gross - o.charges
    for leg in o.pos.legs if o.lots_open > 0 else []:
        q = _leg_quote(mkt, o, leg.symbol, snap)
        if q is None:
            return o.last_mtm
        xside = OrderSide.SELL if leg.side == OrderSide.BUY else OrderSide.BUY
        px = _fill(q, xside, 0)
        qty = leg.lot_size * leg.ratio * o.lots_open
        sign = 1.0 if leg.side == OrderSide.BUY else -1.0
        total += sign * (px - leg.avg_entry_price) * qty - compute_leg_charges_inr(xside, px, qty)
    o.last_mtm = total
    return total


@dataclass
class PlaybookResult:
    name: str
    days: list[date]
    trades: list[PlaybookTrade]
    initial_capital_inr: float
    blocked: list[PlaybookTrade] = field(default_factory=list)
    gate_rejections: list[tuple[str, list[str]]] = field(default_factory=list)
    idle_yield_pct: float = 0.0  # annual % on idle capital (liquid fund pledged as margin)
    cash_buffer_pct: float = 0.0  # share of capital kept as plain cash (earns nothing)
    # Cumulative net P&L at each day's last snapshot: closed trades plus open positions
    # marked to their bid/ask liquidation value (whole book, and per strategy)
    equity_mtm: dict[date, float] = field(default_factory=dict)
    equity_mtm_by_strategy: dict[str, dict[date, float]] = field(default_factory=dict)

    def interest_inr(self, days: list[date] | None = None) -> float:
        """Simple interest on capital parked in a liquid fund over the calendar span of
        `days` (default: the whole run). An assumption, not a backtested return."""
        span = sorted(days if days is not None else self.days)
        if not span or self.idle_yield_pct <= 0:
            return 0.0
        cal_days = (span[-1] - span[0]).days + 1
        parked = self.initial_capital_inr * (1.0 - self.cash_buffer_pct)
        return parked * self.idle_yield_pct / 100.0 * cal_days / 365.0

    def daily_pnl(self, strategy: str | None = None) -> dict[date, float] | None:
        """Day-over-day change of the mark-to-market equity (None without an MTM series)."""
        series = self.equity_mtm if strategy is None else self.equity_mtm_by_strategy.get(strategy)
        if not series and strategy is not None and self.equity_mtm:
            series = {d: 0.0 for d in self.equity_mtm}  # strategy never traded
        if not series:
            return None
        out: dict[date, float] = {}
        prev = level = 0.0
        for d in sorted(set(self.days) | set(series)):
            level = series.get(d, level)
            out[d] = level - prev
            prev = level
        return out

    def summary(
        self, trades: list[PlaybookTrade] | None = None, strategy: str | None = None
    ) -> dict:
        """Risk figures (max DD, worst day, green days, Sharpe) come from the daily
        mark-to-market equity for the whole book (``trades`` None) or one ``strategy``;
        ``closed_*`` keep the exit-date booking. Other subsets only have exit-date booking
        (``risk_basis``)."""
        tr = self.trades if trades is None else trades
        nets = [t.net_pnl_inr for t in tr]
        wins = [n for n in nets if n > 0]
        losses = [n for n in nets if n <= 0]
        daily: dict[date, float] = {d: 0.0 for d in self.days}
        for t in tr:
            daily[t.trading_date] = daily.get(t.trading_date, 0.0) + t.net_pnl_inr

        def _dd(vals_by_day: dict[date, float]) -> float:
            eq = np.cumsum([vals_by_day[d] for d in sorted(vals_by_day)])
            eq0 = np.concatenate([[0.0], eq])
            return float(np.max(np.maximum.accumulate(eq0) - eq0))

        closed_dd = _dd(daily) if daily else 0.0
        mtm = self.daily_pnl(strategy) if (trades is None or strategy is not None) else None
        risk_daily = mtm if mtm is not None else daily
        max_dd = _dd(risk_daily) if risk_daily else 0.0
        vals = np.array(list(risk_daily.values())) if risk_daily else np.array([0.0])
        net = float(sum(nets))
        out = {
            "trades": len(tr),
            "win_rate_pct": round(100 * len(wins) / len(nets), 1) if nets else 0.0,
            "gross_inr": round(sum(t.gross_pnl_inr for t in tr)),
            "charges_inr": round(sum(t.charges_inr for t in tr)),
            "net_inr": round(net),
            "roi_pct": round(100 * net / self.initial_capital_inr, 2),
            "profit_factor": round(sum(wins) / abs(sum(losses)), 2)
            if losses and sum(losses)
            else 99.0,
            "max_dd_pct": round(100 * max_dd / self.initial_capital_inr, 2),
            "worst_day_inr": round(float(vals.min())) if len(vals) else 0,
            "green_days_pct": round(
                100 * float((vals > 0).sum()) / max(1, int((vals != 0).sum())), 1
            ),
            "sharpe": round(float(vals.mean() / vals.std() * math.sqrt(250)), 2)
            if vals.std() > 0
            else 0.0,
            "risk_basis": "mtm" if mtm is not None else "exit_date",
            "closed_max_dd_pct": round(100 * closed_dd / self.initial_capital_inr, 2),
            "closed_worst_day_inr": round(min(daily.values())) if daily else 0,
        }
        if trades is None and self.idle_yield_pct > 0:
            # Whole book only. Trading figures above (incl. max DD) exclude the interest.
            interest = self.interest_inr()
            out["interest_inr"] = round(interest)
            out["net_with_interest_inr"] = round(net + interest)
            out["roi_with_interest_pct"] = round(
                100 * (net + interest) / self.initial_capital_inr, 2
            )
        return out

    def by_strategy(self) -> dict[str, dict]:
        names = sorted({t.strategy for t in self.trades})
        return {
            n: self.summary([t for t in self.trades if t.strategy == n], strategy=n) for n in names
        }


def _features(ctx: MarketContext, rr: float | None) -> dict:
    return {
        "vol_ratio": round(ctx.vol_ratio, 2),
        "avg_range_5d": round(ctx.avg_range_pct_5d, 2),
        "atm_iv": ctx.atm_iv,
        "trendiness": round(ctx.trendiness, 2),
        "orb_width_atr": round((ctx.orb_high - ctx.orb_low) / ctx.atr15, 2)
        if ctx.orb_high is not None and ctx.atr15 > 0
        else None,
        "gap_pct": round(ctx.gap_pct, 2),
        "d_trend": ctx.d_trend,
        "h1_trend": ctx.h1_trend,
        "dte": ctx.dte,
        "minutes": ctx.minutes_since_open,
        "rr": rr,
    }


def _calendar_quotes_sane(mkt: PlaybookMarket, o: _Open, now: pd.Timestamp) -> bool:
    """A same-strike calendar's far leg must be worth more than its near leg."""
    snap = mkt.snapshot_at_or_before(o.intent.underlying, now)
    mids = []
    for leg in sorted(o.pos.legs, key=lambda x: x.expiry):
        q = _leg_quote(mkt, o, leg.symbol, snap)
        if q is None:
            return False
        mids.append(q[2])
    return all(a < b for a, b in zip(mids, mids[1:], strict=False))


def _exit_reason(
    mkt: PlaybookMarket,
    o: _Open,
    spot: float,
    now: pd.Timestamp,
    squareoff: time,
    swing_check: time,
    cal: TradingCalendar | None = None,
    open_premium_targets: bool = True,
    open_premium_stops: bool = True,
) -> str:
    cal = cal or nse_calendar()
    it = o.intent
    t = now.timetz().replace(tzinfo=None)
    judge_underlying = not it.stop_on_close_only or t >= swing_check
    d = it.direction
    if judge_underlying:
        if d == PositionDirection.BULLISH:
            if o.stop_low is not None and spot <= o.stop_low:
                return "STOP"
            if o.target is not None and spot >= o.target:
                return "TARGET"
        elif d == PositionDirection.BEARISH:
            if o.stop_high is not None and spot >= o.stop_high:
                return "STOP"
            if o.target is not None and spot <= o.target:
                return "TARGET"
        if it.structure in {"iron_condor", "credit_spread", "calendar"} and (
            (o.stop_low is not None and spot <= o.stop_low)
            or (o.stop_high is not None and spot >= o.stop_high)
        ):
            return "STOP"
    if judge_underlying and it.trail_atr is not None:
        # ratchet the close-judged stop behind spot (after the stop check above)
        if d == PositionDirection.BULLISH and o.stop_low is not None:
            o.stop_low = max(o.stop_low, spot - it.trail_atr)
        elif d == PositionDirection.BEARISH and o.stop_high is not None:
            o.stop_high = min(o.stop_high, spot + it.trail_atr)
    at_open = (now.hour, now.minute) == (9, 15)
    judge_premium = open_premium_stops or not at_open
    if judge_premium and it.structure == "calendar" and not _calendar_quotes_sane(mkt, o, now):
        judge_premium = False  # sold leg priced at or above the bought leg: a bad print
    has_premium_exit = it.premium_target_pct is not None or it.premium_stop_mult is not None
    if judge_premium and has_premium_exit and o.net_entry < 0:
        snap = mkt.snapshot_at_or_before(it.underlying, now)
        val = _mark_cost_to_close(mkt, o, snap) if snap is not None else None
        if val is not None:
            credit = -o.net_entry
            pnl_unit = val + credit
            if (
                it.premium_target_pct is not None
                and pnl_unit >= it.premium_target_pct * credit
                and (open_premium_targets or not at_open)
            ):
                return "TARGET"
            if it.premium_stop_mult is not None and -pnl_unit >= it.premium_stop_mult * credit:
                return "STOP"
    take = getattr(it, "debit_take_pct", None)
    stop = getattr(it, "debit_stop_pct", None)
    if judge_premium and (take is not None or stop is not None) and o.net_entry > 0:
        snap = mkt.snapshot_at_or_before(it.underlying, now)
        val = _mark_cost_to_close(mkt, o, snap) if snap is not None else None
        if val is not None:
            debit = o.net_entry
            pnl_unit = val - debit
            can_take = open_premium_targets or (now.hour, now.minute) != (9, 15)
            if take is not None and pnl_unit >= take * debit and can_take:
                return "TARGET"
            if stop is not None and -pnl_unit >= stop * debit:
                return "STOP"
    if it.holding == "intraday":
        return "EOD" if t >= squareoff else ""
    # positional: time exits
    # (same NSE-session rules as the live tracker)
    if t >= time(15, 0):
        if cal.expiry_exit_due(now.date(), o.expiry, it.exit_days_before_expiry):
            return "TIME_EXPIRY"
        held = cal.sessions_in(o.entry_day, now.date()) if o.entry_day else 0
        if held >= it.max_hold_days:
            return "TIME_MAX_HOLD"
    if now.date() >= o.expiry:
        return "TIME_EXPIRY"
    return ""


def run_playbook_backtest(
    mkt: PlaybookMarket,
    app_cfg: AppConfig,
    cfg: EngineConfig,
    days: list[date] | None = None,
    events: list[EventWindow] | None = None,
) -> PlaybookResult:
    if cfg.entry_fill not in {"signal", "next_open"}:
        raise ValueError(f"entry_fill must be 'signal' or 'next_open', not {cfg.entry_fill!r}")
    gate = RiskGate(cfg.risk, app_cfg.collateral, app_cfg.execution)
    base_cal = nse_calendar()
    cal = TradingCalendar(
        base_cal.holidays,
        base_cal.special,
        base_cal.known_years,
        observed=set(getattr(mkt, "session_days", ()) or ()),
    )
    liq = app_cfg.liquidity
    col_total = app_cfg.upstox.paper_collateral_inr
    capital = app_cfg.upstox.paper_cash_inr + col_total * (1 - app_cfg.collateral.haircut_pct)
    sq_h, sq_m = (int(x) for x in cfg.risk.auto_squareoff_ist.split(":"))
    squareoff = time(sq_h, sq_m)
    swing_check = time(15, 15)
    run_days = days or mkt.trading_days
    # decide symbols in the live daemon's order (config rules_symbols), not alphabetically:
    # shared limits (concurrency, margin, crash cap) admit whichever comes first
    rank = {s_: i for i, s_ in enumerate(app_cfg.runtime.rules_symbols)}
    symbol_order = sorted(mkt.symbols, key=lambda s_: (rank.get(s_, len(rank)), s_))
    trades: list[PlaybookTrade] = []
    blocked: list[PlaybookTrade] = []
    gate_rejections: list[tuple[str, list[str]]] = []
    latency = pd.Timedelta(minutes=cfg.fill_latency_min)
    book: dict[tuple[str, str], _Open] = {}  # (symbol, book) -> open position; positional persists
    # next_open: sized at the decision, filled at the next session's first snapshot
    pending: dict[tuple[str, str], _Open] = {}
    realized = 0.0
    realized_by: dict[str, float] = {}
    equity: dict[date, float] = {}
    equity_by: dict[str, dict[date, float]] = {}

    def _fill_legs(o: _Open, snap: pd.Timestamp, lots: int) -> bool:
        """(Re)price every leg of a new position at ``snap``; False if a leg has no quote."""
        quotes = [mkt.quote.get((leg.symbol, snap.value)) for leg in o.pos.legs]
        if any(q is None for q in quotes):
            return False
        legs, charges, net_entry = [], 0.0, 0.0
        for leg, q in zip(o.pos.legs, quotes, strict=True):
            o.last_q[leg.symbol] = q
            px = _fill(q, leg.side, cfg.slippage_ticks)
            qty = leg.lot_size * leg.ratio * lots
            charges += compute_leg_charges_inr(leg.side, px, qty)
            net_entry += px if leg.side == OrderSide.BUY else -px
            legs.append(leg.model_copy(update={"avg_entry_price": px}))
        o.pos = o.pos.model_copy(update={"legs": legs})
        o.charges, o.net_entry = charges, net_entry
        return True

    for day in run_days:
        state = DailyRiskState(trading_date=day)
        memory = DayMemory()
        closes = sorted({t for s_ in mkt.symbols for t in mkt.day_bar_closes(s_, day)})
        if not closes:
            continue

        def _finish(key: tuple[str, str], o: _Open, reason: str, when: pd.Timestamp) -> None:
            nonlocal state, realized
            sym = key[0]
            net = o.gross - o.charges
            realized += net
            realized_by[o.intent.strategy] = realized_by.get(o.intent.strategy, 0.0) + net
            state = gate.record_trade_closed(
                state, sym, net, reason.startswith("STOP"), when.to_pydatetime(), capital
            )
            if reason.startswith("STOP"):
                memory.stopped.add((sym, o.intent.strategy, o.intent.direction.value))  # noqa: B023
            trades.append(
                PlaybookTrade(
                    trading_date=when.date(),
                    underlying=sym,
                    strategy=o.intent.strategy,
                    direction=o.intent.direction.value,
                    structure=o.intent.structure,
                    entry_time=o.pos.opened_at,
                    exit_time=when.to_pydatetime(),
                    lots=o.pos.lots,
                    entry_credit_or_debit=round(o.net_entry, 2),
                    gross_pnl_inr=round(o.gross, 2),
                    charges_inr=round(o.charges, 2),
                    exit_reason=reason,
                    reason=o.intent.reason,
                    features=o.features,
                    holding=o.intent.holding,
                    entry_date=o.entry_day,
                    legs=[
                        (
                            leg.side.value,
                            leg.option_type.value,
                            float(leg.strike),
                            leg.expiry.isoformat(),
                            float(leg.avg_entry_price),
                        )
                        for leg in o.pos.legs
                    ],
                )
            )
            del book[key]

        for now in closes:
            if cfg.intraday_stops and now == closes[-1] and hasattr(mkt, "day_leg_prints"):
                from ai_automator.backtest.intraday_stops import intraday_stop_prices

                # live fires these stops between the 09:15 and 15:15 snapshots
                for key, o in list(book.items()):
                    if o.entry_day is None or o.entry_day >= day:
                        continue
                    ohlc = mkt.day_spot_ohlc(key[0], day)
                    if ohlc is None:
                        continue
                    prices = intraday_stop_prices(
                        o, day, cfg.intraday_stops, *ohlc, mkt.day_leg_prints(key[0], day)
                    )
                    if prices is None or any(leg.symbol not in prices for leg in o.pos.legs):
                        continue
                    _close_at(mkt, o, key[0], prices, cfg.slippage_ticks)
                    _finish(key, o, "STOP_INTRADAY", now)
            # ---------------- manage open positions ----------------
            for key, o in list(book.items()):
                sym = key[0]
                bars = mkt.closed(sym, "5m", now, 1)
                if bars.empty or bars.index[-1].date() != day:
                    continue
                spot = float(bars["close"].iloc[-1])
                _leg_quote(mkt, o, o.pos.legs[0].symbol, mkt.snapshot_at_or_before(sym, now))
                reason = _exit_reason(
                    mkt,
                    o,
                    spot,
                    now,
                    squareoff,
                    swing_check,
                    cal,
                    cfg.open_premium_targets,
                    cfg.open_premium_stops,
                )
                d = o.intent.direction
                if (
                    not reason
                    and cfg.partial_at_r is not None
                    and not o.partial_done
                    and o.intent.holding == "intraday"
                    and d != PositionDirection.NEUTRAL
                    and o.lots_open > 1
                ):
                    risk = (
                        o.entry_spot - o.stop_low
                        if d == PositionDirection.BULLISH and o.stop_low is not None
                        else (o.stop_high - o.entry_spot if o.stop_high is not None else 0)
                    )
                    fav = (
                        spot - o.entry_spot
                        if d == PositionDirection.BULLISH
                        else o.entry_spot - spot
                    )
                    if risk > 0 and fav >= cfg.partial_at_r * risk:
                        snap = mkt.snapshot_at_or_after(sym, now + latency)
                        if _close(mkt, o, snap, o.lots_open // 2, cfg.slippage_ticks):
                            o.partial_done = True
                            if d == PositionDirection.BULLISH:
                                o.stop_low = max(o.stop_low or o.entry_spot, o.entry_spot)
                            else:
                                o.stop_high = min(o.stop_high or o.entry_spot, o.entry_spot)
                if not reason:
                    continue
                snap = mkt.snapshot_at_or_after(sym, now + latency) or mkt.snapshot_at_or_before(
                    sym, now + latency
                )
                if not _close(mkt, o, snap, o.lots_open, cfg.slippage_ticks):
                    continue
                _finish(key, o, reason, now)

            # ---------------- next_open fills of yesterday's decisions ----------------
            for key, o in list(pending.items()):
                snap = mkt.snapshot_at_or_before(key[0], now)
                if o.entry_day == day or snap is None or snap.date() != day:
                    continue
                del pending[key]
                if not _fill_legs(o, snap, o.lots_open):
                    gate_rejections.append((o.intent.strategy, ["No next-open quote on a leg"]))
                    continue
                o.entry_day = day
                o.pos = o.pos.model_copy(update={"opened_at": now.to_pydatetime()})
                book[key] = o

            # ---------------- decisions on cadence ----------------
            mins = now.hour * 60 + now.minute
            if mins % cfg.decision_minutes != 0:
                continue
            open_loss: float | None = None  # live-parity open MTM loss, computed on first use
            for sym in symbol_order:
                ctx = mkt.context(sym, now)
                if ctx is None:
                    continue
                for intent, violations in generate_intents(ctx, memory, cfg.params, events):
                    key = (sym, intent.book)
                    if key in book or key in pending:
                        continue
                    if ladder_blocked(intent.strategy, sym, memory):
                        continue
                    if violations:
                        blocked.append(
                            PlaybookTrade(
                                trading_date=day,
                                underlying=sym,
                                strategy=intent.strategy,
                                direction=intent.direction.value,
                                structure=intent.structure,
                                entry_time=now.to_pydatetime(),
                                exit_time=None,
                                lots=0,
                                entry_credit_or_debit=0.0,
                                gross_pnl_inr=0.0,
                                charges_inr=0.0,
                                exit_reason="BLOCKED",
                                reason=intent.reason,
                                blocked_by=violations,
                                holding=intent.holding,
                            )
                        )
                        continue
                    if cfg.entry_fill == "next_open":
                        # contracts chosen and sized on the decision snapshot itself
                        fill_snap = mkt.snapshot_at_or_before(sym, now)
                    else:
                        fill_snap = mkt.snapshot_at_or_after(sym, now + latency)
                    if fill_snap is None:
                        continue
                    chain_df = mkt.chain_at(sym, fill_snap)
                    if chain_df is None:
                        continue
                    plan = build_plan_from_intent(intent, chain_df, fill_snap)
                    if plan is None:
                        continue
                    if intent.holding == "swing":
                        plan = plan.model_copy(update={"product": "NRML"})
                    plan = plan.model_copy(update={"book": intent.book})
                    cash = app_cfg.upstox.paper_cash_inr
                    if cfg.live_parity:
                        # live (RulesDecisionEngine): every selected leg must meet the spread
                        # and per-leg OI floor. Volume is not checked here (old bhavcopies
                        # count contracts, Upstox units); daily data only selects traded legs.
                        thin = []
                        spread_cap = dict(cfg.spread_cap_pct_by_symbol).get(
                            sym, liq.max_bid_ask_spread_pct
                        )
                        for leg in plan.legs:
                            row = chain_df[chain_df["contract_symbol"] == leg.symbol]
                            mid = (leg.bid + leg.ask) / 2
                            if (
                                row.empty
                                or mid <= 0
                                or (leg.ask - leg.bid) / mid * 100 > spread_cap
                                or float(row["oi"].iloc[0])
                                < liq.min_leg_oi_lots * max(1, leg.lot_size)
                            ):
                                thin.append(f"Selected leg {leg.symbol} fails liquidity checks")
                        if thin:
                            gate_rejections.append((intent.strategy, thin))
                            continue
                        # live (orchestrator): open-position losses count in the drawdown
                        # check, and realized + open losses reduce the sizing cash
                        if open_loss is None:
                            open_loss = sum(
                                min(0.0, _mark_net(mkt, x, mkt.snapshot_at_or_before(k[0], now)))
                                for k, x in book.items()
                            )
                        state.advisory_unrealized_pnl_inr = open_loss
                        cash += min(0.0, realized) + open_loss
                    held = [x.pos for x in book.values()] + [x.pos for x in pending.values()]
                    used = sum(p_.margin_used_inr for p_ in held)
                    acct = AccountMarginSnapshot(
                        timestamp=now.to_pydatetime(),
                        cash_balance_inr=cash,
                        liquidbees_value_inr=col_total * app_cfg.collateral.liquidbees_pct,
                        niftybees_value_inr=col_total * app_cfg.collateral.niftybees_pct,
                        utilized_margin_inr=used,
                    )
                    verdict = gate.evaluate_entry(plan, acct, state, held, now.to_pydatetime())
                    if not verdict.approved:
                        gate_rejections.append((intent.strategy, verdict.reasons))
                        continue
                    lots = verdict.approved_lots
                    pos_legs: list[PositionLeg] = []
                    charges = 0.0
                    net_entry = 0.0
                    last_q: dict[str, tuple[float, float, float]] = {}
                    for leg in plan.legs:
                        q = mkt.quote[(leg.symbol, fill_snap.value)]
                        last_q[leg.symbol] = q
                        px = _fill(q, leg.side, cfg.slippage_ticks)
                        qty = leg.lot_size * leg.ratio * lots
                        charges += compute_leg_charges_inr(leg.side, px, qty)
                        net_entry += px if leg.side == OrderSide.BUY else -px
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
                    pos = ActivePosition(
                        position_id=f"POS-{plan.plan_id}",
                        plan_id=plan.plan_id,
                        underlying=sym,
                        sector=plan.sector,
                        is_index=plan.is_index,
                        action=plan.action,
                        direction=plan.direction,
                        lots=lots,
                        legs=pos_legs,
                        invalidation_price_low=plan.invalidation_price_low,
                        invalidation_price_high=plan.invalidation_price_high,
                        target_underlying_price=plan.target_underlying_price,
                        max_loss_cap_inr=max(1.0, verdict.max_loss_cap_inr),
                        margin_used_inr=verdict.estimated_margin_inr,
                        opened_at=now.to_pydatetime(),
                        product=plan.product,
                        book=plan.book,
                    )
                    new = _Open(
                        intent=intent,
                        pos=pos,
                        stop_low=intent.stop_low,
                        stop_high=intent.stop_high,
                        target=intent.target,
                        lots_open=lots,
                        net_entry=net_entry,
                        charges=charges,
                        entry_spot=ctx.spot,
                        features=_features(ctx, verdict.computed_rr),
                        last_q=last_q,
                        entry_day=day,
                    )
                    if cfg.entry_fill == "next_open":
                        pending[key] = new  # priced again at the next session's first snapshot
                    else:
                        book[key] = new
                    memory.fired[(sym, intent.strategy)] = (
                        memory.fired.get((sym, intent.strategy), 0) + 1
                    )

        # intraday safety net: anything intraday still open is closed at the day's last snapshot
        for key, o in list(book.items()):
            if o.intent.holding != "intraday":
                continue
            last = mkt.snapshot_at_or_before(key[0], pd.Timestamp(closes[-1]))
            if _close(mkt, o, last, o.lots_open, cfg.slippage_ticks):
                _finish(key, o, "EOD", pd.Timestamp(closes[-1]))
        # a next_open decision that found no quote on the following session is dropped
        for key, o in list(pending.items()):
            if o.entry_day is not None and o.entry_day < day:
                del pending[key]
                gate_rejections.append((o.intent.strategy, ["No next-session fill"]))

        # end-of-day mark-to-market: closed P&L plus open positions at bid/ask liquidation
        open_by: dict[str, float] = {}
        for key, o in book.items():
            m = _mark_net(mkt, o, mkt.snapshot_at_or_before(key[0], pd.Timestamp(closes[-1])))
            open_by[o.intent.strategy] = open_by.get(o.intent.strategy, 0.0) + m
        equity[day] = realized + sum(open_by.values())
        for strat in set(realized_by) | set(open_by):
            equity_by.setdefault(strat, {})[day] = realized_by.get(strat, 0.0) + open_by.get(
                strat, 0.0
            )

    # end of backtest: mark remaining positional trades out at their last known quotes
    if run_days:
        for key, o in list(book.items()):
            last = mkt.snapshot_at_or_before(key[0], pd.Timestamp(closes[-1]))
            if _close(mkt, o, last, o.lots_open, cfg.slippage_ticks):
                trades.append(
                    PlaybookTrade(
                        trading_date=run_days[-1],
                        underlying=key[0],
                        strategy=o.intent.strategy,
                        direction=o.intent.direction.value,
                        structure=o.intent.structure,
                        entry_time=o.pos.opened_at,
                        exit_time=None,
                        lots=o.pos.lots,
                        entry_credit_or_debit=round(o.net_entry, 2),
                        gross_pnl_inr=round(o.gross, 2),
                        charges_inr=round(o.charges, 2),
                        exit_reason="END_OF_TEST",
                        reason=o.intent.reason,
                        features=o.features,
                        holding=o.intent.holding,
                        entry_date=o.entry_day,
                    )
                )

    return PlaybookResult(
        name=cfg.name,
        days=list(run_days),
        trades=trades,
        initial_capital_inr=capital,
        blocked=blocked,
        gate_rejections=gate_rejections,
        idle_yield_pct=app_cfg.collateral.idle_yield_pct,
        cash_buffer_pct=app_cfg.collateral.cash_buffer_pct,
        equity_mtm=equity,
        equity_mtm_by_strategy=equity_by,
    )
