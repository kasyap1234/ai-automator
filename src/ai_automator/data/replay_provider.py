"""Pure-real Historical Replay provider backed by recorded Parquet sessions."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ai_automator.data.provider import MarketDataProvider, ensure_ist_datetime
from ai_automator.execution_models import QuoteTick
from ai_automator.models import (
    MarketBreadth,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    Timeframe,
    UnderlyingUniverseItem,
)


class ReplayClock:
    """Mutable IST simulation clock for deterministic zero-lookahead replay."""

    def __init__(self, initial: datetime | str) -> None:
        self._now = ensure_ist_datetime(initial)

    @property
    def now(self) -> datetime:
        return self._now

    def advance_to(self, target: datetime | str) -> datetime:
        dt = ensure_ist_datetime(target)
        if dt < self._now:
            raise ValueError(f"ReplayClock cannot move backwards ({dt} < {self._now})")
        self._now = dt
        return self._now

    def set(self, target: datetime | str) -> datetime:
        self._now = ensure_ist_datetime(target)
        return self._now


class ParquetReplayProvider(MarketDataProvider):
    """Serves recorded Parquet market snapshots strictly filtered by timestamp <= clock.now."""

    mode = "replay"

    def __init__(
        self,
        session_dir: Path | str,
        clock: ReplayClock | None = None,
    ) -> None:
        self.session_dir = Path(session_dir)
        if not self.session_dir.exists():
            raise FileNotFoundError(f"Recording directory not found: {self.session_dir}")

        universe_path = self.session_dir / "universe.json"
        if universe_path.exists():
            raw_u = json.loads(universe_path.read_text(encoding="utf-8"))
            self._universe = [UnderlyingUniverseItem.model_validate(item) for item in raw_u]
        else:
            self._universe = []

        candles_path = self.session_dir / "candles.parquet"
        if candles_path.exists():
            self._candles = pd.read_parquet(candles_path)
            self._candles["timestamp"] = pd.to_datetime(self._candles["timestamp"])
            if self._candles["timestamp"].dt.tz is None:
                self._candles["timestamp"] = self._candles["timestamp"].dt.tz_localize(
                    "Asia/Kolkata"
                )
            else:
                self._candles["timestamp"] = self._candles["timestamp"].dt.tz_convert(
                    "Asia/Kolkata"
                )
        else:
            self._candles = pd.DataFrame(
                columns=[
                    "symbol",
                    "timeframe",
                    "timestamp",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "oi",
                ]
            )

        chains_path = self.session_dir / "option_chains.parquet"
        if chains_path.exists():
            self._chains = pd.read_parquet(chains_path)
            self._chains["timestamp"] = pd.to_datetime(self._chains["timestamp"])
            if self._chains["timestamp"].dt.tz is None:
                self._chains["timestamp"] = self._chains["timestamp"].dt.tz_localize("Asia/Kolkata")
            else:
                self._chains["timestamp"] = self._chains["timestamp"].dt.tz_convert("Asia/Kolkata")
        else:
            self._chains = pd.DataFrame()

        breadth_path = self.session_dir / "breadth.parquet"
        if breadth_path.exists():
            self._breadth = pd.read_parquet(breadth_path)
            self._breadth["timestamp"] = pd.to_datetime(self._breadth["timestamp"])
            if self._breadth["timestamp"].dt.tz is None:
                self._breadth["timestamp"] = self._breadth["timestamp"].dt.tz_localize(
                    "Asia/Kolkata"
                )
            else:
                self._breadth["timestamp"] = self._breadth["timestamp"].dt.tz_convert(
                    "Asia/Kolkata"
                )
        else:
            self._breadth = pd.DataFrame()

        self._annotate_candle_close_times()
        self.chain_snapshot_shift = self._align_bar_start_snapshots()

        if clock is not None:
            self.clock = clock
        elif not self._candles.empty:
            self.clock = ReplayClock(self._candles["available_at"].max().to_pydatetime())
        elif not self._chains.empty:
            self.clock = ReplayClock(self._chains["timestamp"].max().to_pydatetime())
        else:
            self.clock = ReplayClock(datetime.now().astimezone())

    _TF_DURATION = {
        "1m": pd.Timedelta(minutes=1),
        "5m": pd.Timedelta(minutes=5),
        "15m": pd.Timedelta(minutes=15),
        "1h": pd.Timedelta(hours=1),
    }

    def _annotate_candle_close_times(self) -> None:
        """Zero-lookahead: a candle becomes visible only once it has CLOSED.

        Candles are stamped with their bar START. Without this, a replay clock at 09:30 would
        see the 09:30 15m bar's final close and, worse, today's complete daily bar.
        Daily bars close at 15:30 IST of their session date.
        """
        if self._candles.empty:
            self._candles["available_at"] = pd.Series(dtype="datetime64[ns, Asia/Kolkata]")
            return
        ts = self._candles["timestamp"]
        dur = self._candles["timeframe"].map(self._TF_DURATION)
        avail = ts + dur.fillna(pd.Timedelta(0))
        is_daily = self._candles["timeframe"] == "1d"
        if is_daily.any():
            avail = avail.where(
                ~is_daily, ts.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
            )
        self._candles["available_at"] = avail

    def _align_bar_start_snapshots(self) -> pd.Timedelta:
        """Detect chains stamped at the bar START (backfilled sessions: spot == that bar's
        close) and shift chain + breadth timestamps to the moment the price existed."""
        if self._chains.empty or self._candles.empty or "spot_price" not in self._chains:
            return pd.Timedelta(0)
        uniq = sorted(self._chains["timestamp"].unique())
        if len(uniq) < 3:
            return pd.Timedelta(0)
        interval = pd.Series(uniq).diff().dropna().mode().iloc[0]
        tf = next((k for k, v in self._TF_DURATION.items() if v == interval), None)
        if tf is None:
            return pd.Timedelta(0)
        sym = str(self._chains["underlying"].iloc[0])
        spots = (
            self._chains[self._chains["underlying"] == sym]
            .groupby("timestamp")["spot_price"]
            .first()
        )
        bars = self._candles[
            (self._candles["symbol"] == sym) & (self._candles["timeframe"] == tf)
        ].set_index("timestamp")["close"]
        joined = pd.concat([spots, bars], axis=1, join="inner").dropna()
        if len(joined) < 3:
            return pd.Timedelta(0)
        match = (joined.iloc[:, 0] - joined.iloc[:, 1]).abs() <= 0.01
        if match.mean() < 0.9:
            return pd.Timedelta(0)
        shift = pd.Timedelta(interval)
        self._chains["timestamp"] = self._chains["timestamp"] + shift
        if not self._breadth.empty:
            self._breadth["timestamp"] = self._breadth["timestamp"] + shift
        return shift

    def _effective_ts(self, as_of: datetime | None) -> pd.Timestamp:
        dt = ensure_ist_datetime(as_of) if as_of is not None else self.clock.now
        return pd.Timestamp(dt)

    def iter_timestamps(self, timeframe: Timeframe | str = Timeframe.M15) -> list[datetime]:
        """Return sorted unique IST timestamps for chronological replay."""
        tf = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
        if self._candles.empty:
            return []
        sub = self._candles[self._candles["timeframe"] == tf]
        return [ts.to_pydatetime() for ts in sorted(sub["timestamp"].unique())]

    async def get_fno_universe(self) -> list[UnderlyingUniverseItem]:
        return list(self._universe)

    async def get_candles(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        limit: int = 200,
        as_of: datetime | None = None,
    ) -> pd.DataFrame:
        tf = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
        cutoff = self._effective_ts(as_of)
        if self._candles.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"])
        mask = (
            (self._candles["symbol"] == symbol)
            & (self._candles["timeframe"] == tf)
            & (self._candles["available_at"] <= cutoff)
        )
        sub = self._candles.loc[mask].sort_values("timestamp").tail(limit)
        if sub.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"])
        out = sub.set_index("timestamp")[["open", "high", "low", "close", "volume", "oi"]].copy()
        return out

    async def get_available_expiries(
        self,
        underlying: str,
        as_of: datetime | None = None,
    ) -> list[date]:
        if self._chains.empty:
            return []
        cutoff = self._effective_ts(as_of)
        mask = (self._chains["underlying"] == underlying) & (self._chains["timestamp"] <= cutoff)
        raw_exp = self._chains.loc[mask, "expiry"].unique()
        return sorted(date.fromisoformat(str(e)[:10]) for e in raw_exp)

    async def get_option_chain(
        self,
        underlying: str,
        expiry: date,
        as_of: datetime | None = None,
    ) -> OptionChainSnapshot | None:
        if self._chains.empty:
            return None
        cutoff = self._effective_ts(as_of)
        exp_str = expiry.isoformat()
        mask = (
            (self._chains["underlying"] == underlying)
            & (self._chains["expiry"] == exp_str)
            & (self._chains["timestamp"] <= cutoff)
        )
        sub = self._chains.loc[mask]
        if sub.empty:
            return None
        latest_ts = sub["timestamp"].max()
        snap_df = sub.loc[sub["timestamp"] == latest_ts]
        first = snap_df.iloc[0]
        contracts = [
            OptionContract(
                symbol=str(r["contract_symbol"]),
                underlying=underlying,
                expiry=expiry,
                strike=float(r["strike"]),
                option_type=OptionType(str(r["option_type"])),
                ltp=float(r["ltp"]),
                bid=float(r["bid"]),
                ask=float(r["ask"]),
                oi=int(r["oi"]),
                oi_change=int(r["oi_change"]),
                volume=int(r["volume"]),
                iv=float(r["iv"]) if pd.notna(r.get("iv")) else None,
                delta=float(r["delta"]) if pd.notna(r.get("delta")) else None,
                gamma=float(r["gamma"]) if pd.notna(r.get("gamma")) else None,
                theta=float(r["theta"]) if pd.notna(r.get("theta")) else None,
                vega=float(r["vega"]) if pd.notna(r.get("vega")) else None,
                lot_size=int(r["lot_size"]),
            )
            for _, r in snap_df.iterrows()
        ]
        return OptionChainSnapshot(
            underlying=underlying,
            spot_price=float(first["spot_price"]),
            futures_price=(
                float(first["futures_price"])
                if pd.notna(first.get("futures_price"))
                else None
            ),
            futures_oi=(
                int(first["futures_oi"]) if pd.notna(first.get("futures_oi")) else None
            ),
            futures_oi_change=(
                int(first["futures_oi_change"])
                if pd.notna(first.get("futures_oi_change"))
                else None
            ),
            timestamp=latest_ts.to_pydatetime(),
            expiry=expiry,
            contracts=contracts,
        )

    async def get_quotes(self, symbols: list[str]) -> dict[str, QuoteTick]:
        """Recorded leg marks available at the replay clock, never future snapshots."""
        if self._chains.empty:
            return {}
        rows = (
            self._chains[
                self._chains["contract_symbol"].isin(symbols)
                & (self._chains["timestamp"] <= self._effective_ts(None))
            ]
            .sort_values("timestamp")
            .drop_duplicates("contract_symbol", keep="last")
        )
        return {
            str(r["contract_symbol"]): QuoteTick(
                symbol=str(r["contract_symbol"]),
                bid=float(r["bid"]),
                ask=float(r["ask"]),
                ltp=float(r["ltp"]),
            )
            for _, r in rows.iterrows()
        }

    async def get_market_breadth(
        self,
        as_of: datetime | None = None,
    ) -> MarketBreadth | None:
        if self._breadth.empty:
            return None
        cutoff = self._effective_ts(as_of)
        sub = self._breadth.loc[self._breadth["timestamp"] <= cutoff]
        if sub.empty:
            return None
        row = sub.sort_values("timestamp").iloc[-1]
        sector_rs = json.loads(row["sector_rs_json"]) if row.get("sector_rs_json") else {}
        return MarketBreadth(
            timestamp=row["timestamp"].to_pydatetime(),
            advances=int(row["advances"]),
            declines=int(row["declines"]),
            unchanged=int(row["unchanged"]),
            ad_ratio=float(row["ad_ratio"]),
            india_vix=float(row["india_vix"]) if pd.notna(row.get("india_vix")) else None,
            nifty_change_pct=float(row["nifty_change_pct"]),
            sector_rs=sector_rs,
        )

    async def ping(self) -> bool:
        return self.session_dir.exists()
