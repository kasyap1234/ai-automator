"""Session recorder & CSV/Parquet importer for pure-real Historical Replay."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ai_automator.data.provider import IST, ensure_ist_datetime
from ai_automator.models import (
    MarketBreadth,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    Timeframe,
    UnderlyingUniverseItem,
)


class SessionRecorder:
    """Persists real live or imported F&O market data into structured Parquet files."""

    def __init__(self, session_dir: Path | str, chain_parts: bool = False) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        # chain_parts: each flush writes only its new option-chain rows to a small part file
        # instead of re-reading and rewriting the whole day's file (that grew the live
        # daemon by ~250 MB over a session on a 1 GB VM). consolidate_chain_parts() merges
        # them into option_chains.parquet once the session is over.
        self.chain_parts = chain_parts
        self._part_seq = 0
        self._candles_frames: list[pd.DataFrame] = []
        self._chain_rows: list[dict] = []
        self._breadth_rows: list[dict] = []
        self._universe: dict[str, UnderlyingUniverseItem] = {}

    @property
    def universe_path(self) -> Path:
        return self.session_dir / "universe.json"

    @property
    def candles_path(self) -> Path:
        return self.session_dir / "candles.parquet"

    @property
    def option_chains_path(self) -> Path:
        return self.session_dir / "option_chains.parquet"

    @property
    def chain_parts_dir(self) -> Path:
        return self.session_dir / "option_chains.parts"

    @property
    def breadth_path(self) -> Path:
        return self.session_dir / "breadth.parquet"

    def record_universe(self, items: list[UnderlyingUniverseItem]) -> None:
        for item in items:
            self._universe[item.symbol] = item

    def record_candles(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        df: pd.DataFrame,
    ) -> None:
        if df.empty:
            return
        tf = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
        work = df.copy()
        if "timestamp" not in work.columns:
            work["timestamp"] = work.index
        ts = pd.to_datetime(work["timestamp"])
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(IST)
        else:
            ts = ts.dt.tz_convert(IST)
        work["timestamp"] = ts
        work["symbol"] = symbol
        work["timeframe"] = tf
        if "oi" not in work.columns:
            work["oi"] = 0
        cols = ["symbol", "timeframe", "timestamp", "open", "high", "low", "close", "volume", "oi"]
        self._candles_frames.append(work[cols].reset_index(drop=True))

    def record_option_chain(self, snapshot: OptionChainSnapshot) -> None:
        ts = ensure_ist_datetime(snapshot.timestamp)
        for c in snapshot.contracts:
            self._chain_rows.append(
                {
                    "underlying": snapshot.underlying,
                    "timestamp": ts,
                    "expiry": snapshot.expiry.isoformat(),
                    "spot_price": float(snapshot.spot_price),
                    "futures_price": (
                        float(snapshot.futures_price)
                        if snapshot.futures_price is not None
                        else None
                    ),
                    "futures_oi": snapshot.futures_oi,
                    "futures_oi_change": snapshot.futures_oi_change,
                    "contract_symbol": c.symbol,
                    "strike": float(c.strike),
                    "option_type": c.option_type.value,
                    "ltp": float(c.ltp),
                    "bid": float(c.bid),
                    "ask": float(c.ask),
                    "oi": int(c.oi),
                    "oi_change": int(c.oi_change),
                    "volume": int(c.volume),
                    "iv": c.iv,
                    "delta": c.delta,
                    "gamma": c.gamma,
                    "theta": c.theta,
                    "vega": c.vega,
                    "lot_size": int(c.lot_size),
                }
            )

    def record_breadth(self, breadth: MarketBreadth) -> None:
        self._breadth_rows.append(
            {
                "timestamp": ensure_ist_datetime(breadth.timestamp),
                "advances": breadth.advances,
                "declines": breadth.declines,
                "unchanged": breadth.unchanged,
                "ad_ratio": breadth.ad_ratio,
                "india_vix": breadth.india_vix,
                "nifty_change_pct": breadth.nifty_change_pct,
                "sector_rs_json": json.dumps(breadth.sector_rs),
            }
        )

    def flush(self) -> None:
        """Persist buffered records to disk, merging with any existing Parquet files."""
        if self._universe:
            existing: dict[str, dict] = {}
            if self.universe_path.exists():
                for row in json.loads(self.universe_path.read_text(encoding="utf-8")):
                    existing[row["symbol"]] = row
            for sym, item in self._universe.items():
                existing[sym] = item.model_dump(mode="json")
            self.universe_path.write_text(
                json.dumps(list(existing.values()), indent=2),
                encoding="utf-8",
            )

        if self._candles_frames:
            new_df = pd.concat(self._candles_frames, ignore_index=True)
            if self.candles_path.exists():
                old_df = pd.read_parquet(self.candles_path)
                new_df = pd.concat([old_df, new_df], ignore_index=True)
            new_df = new_df.drop_duplicates(
                subset=["symbol", "timeframe", "timestamp"], keep="last"
            ).sort_values(["symbol", "timeframe", "timestamp"])
            pq.write_table(pa.Table.from_pandas(new_df, preserve_index=False), self.candles_path)
            self._candles_frames.clear()

        if self._chain_rows and self.chain_parts:
            self.chain_parts_dir.mkdir(parents=True, exist_ok=True)
            while True:
                self._part_seq += 1
                part = self.chain_parts_dir / f"part-{self._part_seq:05d}.parquet"
                if not part.exists():
                    break
            tmp = part.with_suffix(".tmp")
            pq.write_table(
                pa.Table.from_pandas(pd.DataFrame(self._chain_rows), preserve_index=False), tmp
            )
            tmp.replace(part)
            self._chain_rows.clear()
        elif self._chain_rows:
            new_chains = pd.DataFrame(self._chain_rows)
            if self.option_chains_path.exists():
                old_chains = pd.read_parquet(self.option_chains_path)
                new_chains = pd.concat([old_chains, new_chains], ignore_index=True)
            new_chains = new_chains.drop_duplicates(
                subset=["underlying", "timestamp", "expiry", "strike", "option_type"],
                keep="last",
            ).sort_values(["underlying", "timestamp", "expiry", "strike", "option_type"])
            pq.write_table(
                pa.Table.from_pandas(new_chains, preserve_index=False),
                self.option_chains_path,
            )
            self._chain_rows.clear()

        if self._breadth_rows:
            new_breadth = pd.DataFrame(self._breadth_rows)
            if self.breadth_path.exists():
                old_breadth = pd.read_parquet(self.breadth_path)
                new_breadth = pd.concat([old_breadth, new_breadth], ignore_index=True)
            new_breadth = new_breadth.drop_duplicates(
                subset=["timestamp"], keep="last"
            ).sort_values("timestamp")
            pq.write_table(
                pa.Table.from_pandas(new_breadth, preserve_index=False),
                self.breadth_path,
            )
            self._breadth_rows.clear()

    def consolidate_chain_parts(self) -> int:
        """Merge option_chains.parts/*.parquet (and any existing option_chains.parquet) into
        option_chains.parquet, then remove the parts. Returns the rows written (0 if none)."""
        parts = sorted(self.chain_parts_dir.glob("part-*.parquet"))
        if not parts:
            return 0
        frames = [pd.read_parquet(p) for p in parts]
        if self.option_chains_path.exists():
            frames.insert(0, pd.read_parquet(self.option_chains_path))
        frames = [f for f in frames if not f.empty]
        if not frames:
            return 0
        chains = pd.concat(frames, ignore_index=True)
        chains = chains.drop_duplicates(
            subset=["underlying", "timestamp", "expiry", "strike", "option_type"], keep="last"
        ).sort_values(["underlying", "timestamp", "expiry", "strike", "option_type"])
        tmp = self.option_chains_path.with_suffix(".tmp")
        pq.write_table(pa.Table.from_pandas(chains, preserve_index=False), tmp)
        tmp.replace(self.option_chains_path)
        for p in parts:
            p.unlink(missing_ok=True)
        for leftover in self.chain_parts_dir.glob("*.tmp"):
            leftover.unlink(missing_ok=True)
        try:
            self.chain_parts_dir.rmdir()
        except OSError:
            pass
        self._part_seq = 0
        return len(chains)

    def import_candles_csv(
        self,
        csv_path: Path | str,
        symbol: str | None = None,
        timeframe: Timeframe | str | None = None,
    ) -> int:
        """Import a generic OHLCV(+OI) CSV into the session's candles.parquet."""
        df = pd.read_csv(csv_path)
        if df.empty:
            return 0
        if "symbol" not in df.columns:
            if not symbol:
                raise ValueError("symbol must be provided if CSV has no 'symbol' column")
            df["symbol"] = symbol
        if "timeframe" not in df.columns:
            if not timeframe:
                raise ValueError("timeframe must be provided if CSV has no 'timeframe' column")
            df["timeframe"] = (
                timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
            )
        if "oi" not in df.columns:
            df["oi"] = 0
        ts = pd.to_datetime(df["timestamp"])
        if ts.dt.tz is None:
            ts = ts.dt.tz_localize(IST)
        else:
            ts = ts.dt.tz_convert(IST)
        df["timestamp"] = ts
        pairs = df[["symbol", "timeframe"]].drop_duplicates().itertuples(index=False)
        for sym_val, tf_val in pairs:
            sub = df[(df["symbol"] == sym_val) & (df["timeframe"] == tf_val)]
            self.record_candles(str(sym_val), str(tf_val), sub)
        self.flush()
        return len(df)

    def import_option_chain_csv(self, csv_path: Path | str) -> int:
        """Import a generic option-chain CSV into the session's option_chains.parquet."""
        df = pd.read_csv(csv_path)
        if df.empty:
            return 0
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        if df["timestamp"].dt.tz is None:
            df["timestamp"] = df["timestamp"].dt.tz_localize(IST)
        else:
            df["timestamp"] = df["timestamp"].dt.tz_convert(IST)

        grouped = df.groupby(["underlying", "timestamp", "expiry"], sort=True)
        for (underlying, ts, expiry_val), grp in grouped:
            first = grp.iloc[0]
            contracts = [
                OptionContract(
                    symbol=str(
                        r.get("contract_symbol")
                        or f"{underlying}_{r['strike']}_{r['option_type']}"
                    ),
                    underlying=str(underlying),
                    expiry=date.fromisoformat(str(expiry_val)[:10]),
                    strike=float(r["strike"]),
                    option_type=OptionType(str(r["option_type"]).upper()),
                    ltp=float(r["ltp"]),
                    bid=float(r.get("bid", 0.0)),
                    ask=float(r.get("ask", 0.0)),
                    oi=int(r.get("oi", 0)),
                    oi_change=int(r.get("oi_change", 0)),
                    volume=int(r.get("volume", 0)),
                    iv=float(r["iv"]) if pd.notna(r.get("iv")) else None,
                    delta=float(r["delta"]) if pd.notna(r.get("delta")) else None,
                    gamma=float(r["gamma"]) if pd.notna(r.get("gamma")) else None,
                    theta=float(r["theta"]) if pd.notna(r.get("theta")) else None,
                    vega=float(r["vega"]) if pd.notna(r.get("vega")) else None,
                    lot_size=int(r.get("lot_size", 1)),
                )
                for _, r in grp.iterrows()
            ]
            snap = OptionChainSnapshot(
                underlying=str(underlying),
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
                timestamp=ts.to_pydatetime() if isinstance(ts, pd.Timestamp) else ts,
                expiry=date.fromisoformat(str(expiry_val)[:10]),
                contracts=contracts,
            )
            self.record_option_chain(snap)
        self.flush()
        return len(df)
