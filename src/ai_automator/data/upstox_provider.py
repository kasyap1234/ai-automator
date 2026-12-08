"""Direct Upstox v2/v3 market data provider supporting Extended Analytics tokens."""

from __future__ import annotations

import gzip
import json
import logging
import os
import time as py_time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pandas as pd

from ai_automator.config import UpstoxConfig
from ai_automator.data.provider import IST, MarketDataProvider, ensure_ist_datetime
from ai_automator.execution_models import QuoteTick
from ai_automator.models import (
    MarketBreadth,
    OptionChainSnapshot,
    OptionContract,
    OptionType,
    Timeframe,
    UnderlyingUniverseItem,
)

_INDEX_KEYS: dict[str, str] = {
    "NIFTY": "NSE_INDEX|Nifty 50",
    "BANKNIFTY": "NSE_INDEX|Nifty Bank",
    "FINNIFTY": "NSE_INDEX|Nifty Fin Service",
    "MIDCPNIFTY": "NSE_INDEX|NIFTY MID SELECT",
    "SENSEX": "BSE_INDEX|SENSEX",
}
# Indices whose options are not in the NSE instrument master: expiries, lot sizes and
# contract symbols come from /v2/option/contract instead (once per instrument day)
_CONTRACT_API_INDICES = {"SENSEX"}
_INDIA_VIX_KEY = "NSE_INDEX|India VIX"

_CANDLE_TF_MAP: dict[str, tuple[str, int, int]] = {
    "5m": ("minutes", 5, 7),
    "15m": ("minutes", 15, 10),
    "1h": ("hours", 1, 30),
    "1d": ("days", 1, 480),  # ~320 sessions: regime vol percentile needs a year of history
}

_CACHE_TTL_SECONDS = 12 * 3600

logger = logging.getLogger(__name__)


def _empty_candles_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "oi"])


def _parse_expiry(raw: Any) -> date | None:
    if raw is None:
        return None
    if isinstance(raw, int | float):
        sec = float(raw) / 1000.0 if raw > 10_000_000_000 else float(raw)
        return datetime.fromtimestamp(sec, tz=IST).date()
    text = str(raw).strip()
    if not text:
        return None
    if text.isdigit():
        num = float(text)
        sec = num / 1000.0 if num > 10_000_000_000 else num
        return datetime.fromtimestamp(sec, tz=IST).date()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


class UpstoxDataProvider(MarketDataProvider):
    """Async REST client wrapping Upstox V2/V3 market data endpoints."""

    mode = "upstox"

    def __init__(
        self,
        config: UpstoxConfig,
        access_token: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._access_token = access_token or os.getenv(config.access_token_env, "")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=config.timeout_seconds)

        self._loaded = False
        self._loaded_on: date | None = None
        self._lot_by_expiry: dict[tuple[str, date], int] = {}
        self._universe: list[UnderlyingUniverseItem] = []
        self._equity_keys: dict[str, str] = {}
        self._lot_sizes: dict[str, int] = {}
        self._expiries_by_underlying: dict[str, list[date]] = {}
        self._futures_by_underlying: dict[str, list[tuple[date, str]]] = {}
        self._symbol_to_key: dict[str, str] = {}
        self._key_to_symbol: dict[str, str] = {}

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _api_headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Authorization": f"Bearer {self._access_token}",
        }

    async def _api_get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.config.base_url.rstrip('/')}{path}"
        resp = await self._client.get(url, params=params, headers=self._api_headers())
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("status") == "error":
            raise RuntimeError(f"Upstox error on {path}: {data}")
        return data if isinstance(data, dict) else {"data": data}

    @staticmethod
    def _instrument_day(ts: datetime) -> date:
        """Upstox republishes the instrument master early morning; a "day" starts 07:00 IST."""
        return (ts.astimezone(IST) - timedelta(hours=7)).date()

    async def _load_instrument_rows(self) -> list[dict[str, Any]]:
        cache_path = Path(self.config.instruments_cache_path)
        use_cache = False
        if cache_path.exists():
            mtime = cache_path.stat().st_mtime
            fresh = (py_time.time() - mtime) < _CACHE_TTL_SECONDS
            same_day = self._instrument_day(
                datetime.fromtimestamp(mtime, tz=IST)
            ) == self._instrument_day(datetime.now(tz=IST))
            use_cache = fresh and same_day
        if use_cache:
            raw_bytes = cache_path.read_bytes()
        else:
            resp = await self._client.get(
                self.config.instruments_url,
                follow_redirects=True,
            )
            resp.raise_for_status()
            raw_bytes = resp.content
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(raw_bytes)

        try:
            decoded = gzip.decompress(raw_bytes)
        except OSError:
            decoded = raw_bytes
        parsed = json.loads(decoded.decode("utf-8"))
        return parsed if isinstance(parsed, list) else []

    async def _ensure_instruments(self) -> None:
        now = datetime.now(tz=IST)
        today = now.date()
        if self._loaded and self._loaded_on == self._instrument_day(now):
            return
        if self._loaded:
            # long-running daemon: NSE lists new weekly expiries and revises lot sizes, so
            # reload the instrument master once per day (the 12h file cache re-downloads it)
            try:
                rows = await self._load_instrument_rows()
            except Exception as exc:
                logger.warning("Instrument master refresh failed; keeping yesterday's: %s", exc)
                self._loaded_on = self._instrument_day(now)
                return
        else:
            rows = await self._load_instrument_rows()
        self._lot_sizes = {}
        self._lot_by_expiry = {}
        # rebuilt from today's master so expired contracts don't pile up in a long-running
        # daemon (chain fetches re-add what they return)
        self._symbol_to_key = {}
        self._key_to_symbol = {}
        self._equity_keys = {}

        expiries_set: dict[str, set[date]] = {}
        futures_map: dict[str, list[tuple[date, str]]] = {}

        for row in rows:
            segment = str(row.get("segment") or "").upper()
            inst_type = str(row.get("instrument_type") or "").upper()
            inst_key = str(row.get("instrument_key") or "").strip()
            trading_sym = str(row.get("trading_symbol") or "").strip().upper()
            if not inst_key:
                continue

            if segment == "NSE_EQ" and inst_type == "EQ" and trading_sym:
                self._equity_keys[trading_sym] = inst_key
                self._symbol_to_key[trading_sym] = inst_key
                self._key_to_symbol[inst_key] = trading_sym
                continue

            if segment != "NSE_FO":
                continue

            underlying = str(
                row.get("underlying_symbol")
                or row.get("asset_symbol")
                or row.get("name")
                or ""
            ).strip().upper()
            if not underlying:
                continue
            exp_date = _parse_expiry(row.get("expiry"))
            if exp_date is None:
                continue

            if inst_type in {"CE", "PE"}:
                expiries_set.setdefault(underlying, set()).add(exp_date)
                lot = int(row.get("lot_size") or 1)
                if lot > 0:
                    self._lot_by_expiry[(underlying, exp_date)] = lot
                if trading_sym:
                    self._symbol_to_key[trading_sym] = inst_key
                    self._key_to_symbol[inst_key] = trading_sym
            elif inst_type == "FUT":
                futures_map.setdefault(underlying, []).append((exp_date, inst_key))
                if trading_sym:
                    self._symbol_to_key[trading_sym] = inst_key

        self._expiries_by_underlying = {u: sorted(exps) for u, exps in expiries_set.items()}
        # default lot size per underlying = the nearest listed expiry's (current contracts)
        for (und, exp_d), lot in sorted(self._lot_by_expiry.items(), key=lambda kv: kv[0][1]):
            if exp_d >= today and und not in self._lot_sizes:
                self._lot_sizes[und] = lot
        for (und, _exp_d), lot in self._lot_by_expiry.items():
            self._lot_sizes.setdefault(und, lot)
        self._futures_by_underlying = {
            u: sorted(futs, key=lambda x: x[0]) for u, futs in futures_map.items()
        }

        universe: list[UnderlyingUniverseItem] = []
        for idx_sym in _INDEX_KEYS:
            if idx_sym in self._expiries_by_underlying and idx_sym not in _CONTRACT_API_INDICES:
                universe.append(
                    UnderlyingUniverseItem(
                        symbol=idx_sym,
                        exchange="NSE",
                        is_index=True,
                        sector="INDEX",
                        lot_size=self._lot_sizes.get(idx_sym, 25),
                        has_weekly_expiry=(idx_sym == "NIFTY"),
                    )
                )

        eq_underlyings = sorted(
            u
            for u in self._expiries_by_underlying
            if u not in _INDEX_KEYS and u in self._equity_keys
        )
        for sym in eq_underlyings:
            universe.append(
                UnderlyingUniverseItem(
                    symbol=sym,
                    exchange="NSE",
                    is_index=False,
                    sector="BROAD",
                    lot_size=self._lot_sizes.get(sym, 1),
                    has_weekly_expiry=False,
                )
            )

        if self.config.max_universe_symbols > 0:
            universe = universe[: self.config.max_universe_symbols]

        self._universe = universe
        self._loaded = True
        self._loaded_on = self._instrument_day(now)

    def _resolve_underlying_key(self, symbol: str) -> str:
        sym_u = symbol.strip().upper()
        return _INDEX_KEYS.get(sym_u) or self._equity_keys.get(sym_u) or ""

    async def get_fno_universe(self) -> list[UnderlyingUniverseItem]:
        await self._ensure_instruments()
        return list(self._universe)

    @staticmethod
    def _parse_candle_rows(rows: list[list[Any]]) -> pd.DataFrame:
        if not rows:
            return _empty_candles_df()
        records = []
        for r in rows:
            if not isinstance(r, list | tuple) or len(r) < 6:
                continue
            records.append(
                {
                    "timestamp": r[0],
                    "open": r[1],
                    "high": r[2],
                    "low": r[3],
                    "close": r[4],
                    "volume": r[5],
                    "oi": r[6] if len(r) > 6 else 0,
                }
            )
        if not records:
            return _empty_candles_df()
        df = pd.DataFrame(records)
        idx = pd.to_datetime(df["timestamp"], utc=False)
        if idx.dt.tz is None:
            idx = idx.dt.tz_localize(IST)
        else:
            idx = idx.dt.tz_convert(IST)
        df.index = idx
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["oi"] = pd.to_numeric(df["oi"], errors="coerce").fillna(0).astype(int)
        return df[["open", "high", "low", "close", "volume", "oi"]]

    async def get_candles(
        self,
        symbol: str,
        timeframe: Timeframe | str,
        limit: int = 200,
        as_of: datetime | None = None,
    ) -> pd.DataFrame:
        await self._ensure_instruments()
        inst_key = self._resolve_underlying_key(symbol) or self._symbol_to_key.get(
            symbol.strip().upper(), ""
        )
        if not inst_key:
            return _empty_candles_df()

        tf_str = timeframe.value if isinstance(timeframe, Timeframe) else str(timeframe)
        if tf_str not in _CANDLE_TF_MAP:
            return _empty_candles_df()
        unit, interval, lookback_days = _CANDLE_TF_MAP[tf_str]

        end_dt = ensure_ist_datetime(as_of) if as_of else datetime.now(tz=IST)
        from_date = (end_dt.date() - timedelta(days=lookback_days)).isoformat()
        to_date = end_dt.date().isoformat()
        encoded_key = quote(inst_key, safe="")

        hist_res = await self._api_get(
            f"/v3/historical-candle/{encoded_key}/{unit}/{interval}/{to_date}/{from_date}"
        )
        frames = [self._parse_candle_rows(hist_res.get("data", {}).get("candles") or [])]

        if tf_str in {"5m", "15m", "1h"}:
            try:
                intra_res = await self._api_get(
                    f"/v3/historical-candle/intraday/{encoded_key}/{unit}/{interval}"
                )
                frames.append(
                    self._parse_candle_rows(intra_res.get("data", {}).get("candles") or [])
                )
            except Exception as exc:
                logger.warning("Upstox intraday %s candles for %s failed: %s", tf_str, symbol, exc)

        non_empty = [f for f in frames if not f.empty]
        if not non_empty:
            return _empty_candles_df()

        combined = pd.concat(non_empty)
        combined = combined.loc[~combined.index.duplicated(keep="last")].sort_index()
        if as_of is not None:
            combined = combined.loc[combined.index <= end_dt]
        return combined.tail(limit)

    async def get_available_expiries(
        self,
        underlying: str,
        as_of: datetime | None = None,
    ) -> list[date]:
        await self._ensure_instruments()
        sym_u = underlying.strip().upper()
        ref_date = (
            ensure_ist_datetime(as_of).date() if as_of else datetime.now(tz=IST).date()
        )
        cached = [d for d in self._expiries_by_underlying.get(sym_u, []) if d >= ref_date]
        if cached:
            return cached

        inst_key = self._resolve_underlying_key(sym_u)
        if not inst_key:
            return []
        expiries = await self._load_contracts(sym_u, inst_key)
        return [d for d in expiries if d >= ref_date]

    async def _load_contracts(self, sym_u: str, inst_key: str) -> list[date]:
        """Expiries, lot sizes and contract symbols of one underlying from the option-contract
        API (indices outside the NSE master, e.g. SENSEX). Cached until the next daily
        instrument reload, which rebuilds the expiry map from the NSE master only."""
        res = await self._api_get("/v2/option/contract", params={"instrument_key": inst_key})
        expiries: set[date] = set()
        for row in res.get("data") or []:
            exp_d = _parse_expiry(row.get("expiry"))
            if exp_d is None:
                continue
            expiries.add(exp_d)
            lot = int(row.get("lot_size") or 0)
            if lot > 0:
                self._lot_by_expiry[(sym_u, exp_d)] = lot
            key = str(row.get("instrument_key") or "").strip()
            trading_sym = str(row.get("trading_symbol") or "").strip().upper()
            if key and trading_sym:
                self._symbol_to_key[trading_sym] = key
                self._key_to_symbol[key] = trading_sym
        out = sorted(expiries)
        if out and sym_u in _CONTRACT_API_INDICES:
            self._expiries_by_underlying[sym_u] = out
            nearest = next((self._lot_by_expiry.get((sym_u, d)) for d in out), None)
            if nearest:
                self._lot_sizes[sym_u] = nearest
        return out

    async def _fetch_nearest_futures(
        self,
        underlying: str,
        ref_date: date,
    ) -> tuple[float | None, int | None, int | None]:
        fut_list = self._futures_by_underlying.get(underlying, [])
        active = [key for exp_d, key in fut_list if exp_d >= ref_date]
        if not active:
            return None, None, None
        fut_key = active[0]
        try:
            res = await self._api_get("/v2/market-quote/quotes", params={"instrument_key": fut_key})
            payload = next(iter((res.get("data") or {}).values()), None)
            if not isinstance(payload, dict):
                return None, None, None
            ltp = _opt_float(payload.get("last_price"))
            oi = int(payload["oi"]) if payload.get("oi") is not None else None
            return ltp, oi, None
        except Exception:
            return None, None, None

    async def get_option_chain(
        self,
        underlying: str,
        expiry: date,
        as_of: datetime | None = None,
    ) -> OptionChainSnapshot | None:
        await self._ensure_instruments()
        sym_u = underlying.strip().upper()
        inst_key = self._resolve_underlying_key(sym_u)
        if not inst_key:
            return None

        res = await self._api_get(
            "/v2/option/chain",
            params={"instrument_key": inst_key, "expiry_date": expiry.isoformat()},
        )
        rows = res.get("data") or []
        if not rows:
            return None

        spot = float(rows[0].get("underlying_spot_price") or 0.0)
        if spot <= 0:
            return None

        lot_size = self._lot_by_expiry.get((sym_u, expiry)) or self._lot_sizes.get(sym_u, 1)
        contracts: list[OptionContract] = []
        for row in rows:
            strike = float(row.get("strike_price") or 0.0)
            if strike <= 0:
                continue
            for field_name, opt_type in (
                ("call_options", OptionType.CE),
                ("put_options", OptionType.PE),
            ):
                opt = row.get(field_name)
                if not isinstance(opt, dict):
                    continue
                md = opt.get("market_data") or {}
                greeks = opt.get("option_greeks") or {}
                opt_key = str(opt.get("instrument_key") or "").strip()
                ltp = float(md.get("ltp") or 0.0)
                # keep 0 when there is no quote: plan building skips quote-less strikes
                # (the backtest never selects contracts without a market) - LTP is not a fill
                bid = float(md.get("bid_price") or 0.0)
                ask = float(md.get("ask_price") or 0.0)
                oi = int(md.get("oi") or 0)
                prev_oi = int(md.get("prev_oi") or 0)
                volume = int(md.get("volume") or 0)

                strike_label = int(strike) if strike.is_integer() else strike
                sym = (
                    self._key_to_symbol.get(opt_key)
                    or f"{sym_u}_{strike_label}_{opt_type.value}"
                )
                if opt_key:
                    self._symbol_to_key[sym] = opt_key
                    self._key_to_symbol[opt_key] = sym

                contracts.append(
                    OptionContract(
                        symbol=sym,
                        underlying=sym_u,
                        expiry=expiry,
                        strike=strike,
                        option_type=opt_type,
                        ltp=ltp,
                        bid=bid,
                        ask=ask,
                        oi=oi,
                        oi_change=oi - prev_oi,
                        volume=volume,
                        iv=_opt_float(greeks.get("iv")),
                        delta=_opt_float(greeks.get("delta")),
                        gamma=_opt_float(greeks.get("gamma")),
                        theta=_opt_float(greeks.get("theta")),
                        vega=_opt_float(greeks.get("vega")),
                        lot_size=lot_size,
                    )
                )

        ts = ensure_ist_datetime(as_of) if as_of else datetime.now(tz=IST)
        fut_price, fut_oi, fut_oi_chg = await self._fetch_nearest_futures(sym_u, ts.date())
        return OptionChainSnapshot(
            underlying=sym_u,
            spot_price=spot,
            futures_price=fut_price,
            futures_oi=fut_oi,
            futures_oi_change=fut_oi_chg,
            timestamp=ts,
            expiry=expiry,
            contracts=contracts,
        )

    async def get_market_breadth(
        self,
        as_of: datetime | None = None,
    ) -> MarketBreadth | None:
        vix_ltp: float | None = None
        try:
            res = await self._api_get(
                "/v2/market-quote/quotes",
                params={"instrument_key": _INDIA_VIX_KEY},
            )
            payload = next(iter((res.get("data") or {}).values()), None)
            if isinstance(payload, dict):
                vix_ltp = _opt_float(payload.get("last_price"))
        except Exception:
            vix_ltp = None
        ts = ensure_ist_datetime(as_of) if as_of else datetime.now(tz=IST)
        return MarketBreadth(timestamp=ts, india_vix=vix_ltp)

    async def get_quote_tick(self, symbol: str) -> QuoteTick:
        await self._ensure_instruments()
        sym_u = symbol.strip().upper()
        inst_key = self._symbol_to_key.get(sym_u) or self._resolve_underlying_key(sym_u)
        if not inst_key:
            raise KeyError(f"Unknown Upstox symbol: {symbol}")

        res = await self._api_get(
            "/v2/market-quote/quotes",
            params={"instrument_key": inst_key},
        )
        payload = next(iter((res.get("data") or {}).values()), None)
        if not isinstance(payload, dict):
            raise RuntimeError(f"Missing quote data for {symbol}")

        ltp = float(payload.get("last_price") or 0.0)
        depth = payload.get("depth") or {}
        buy_levels = depth.get("buy") or []
        sell_levels = depth.get("sell") or []
        bid = float(buy_levels[0].get("price") or 0.0) if buy_levels else 0.0
        ask = float(sell_levels[0].get("price") or 0.0) if sell_levels else 0.0
        return QuoteTick(
            symbol=symbol,
            bid=bid,
            ask=ask,
            ltp=ltp,
            tick_size=0.05,
        )

    async def get_quotes(self, symbols: list[str]) -> dict[str, QuoteTick]:
        """Batch best bid/ask/LTP for option legs (one request per 450 instruments)."""
        await self._ensure_instruments()
        # after a restart, contracts of contract-API indices are unknown until loaded
        for und in {s.split()[0].upper() for s in symbols if s.split()} & _CONTRACT_API_INDICES:
            if und not in self._expiries_by_underlying:
                try:
                    await self._load_contracts(und, _INDEX_KEYS[und])
                except Exception as exc:
                    logger.warning("Contract list for %s unavailable: %s", und, exc)
        key_by_symbol: dict[str, str] = {}
        for sym in symbols:
            key = self._symbol_to_key.get(sym.strip().upper()) or self._symbol_to_key.get(sym)
            if key:
                key_by_symbol[sym] = key
        symbol_by_key = {k: s for s, k in key_by_symbol.items()}
        out: dict[str, QuoteTick] = {}
        keys = list(symbol_by_key)
        for i in range(0, len(keys), 450):
            chunk = keys[i : i + 450]
            res = await self._api_get(
                "/v2/market-quote/quotes", params={"instrument_key": ",".join(chunk)}
            )
            for payload in (res.get("data") or {}).values():
                if not isinstance(payload, dict):
                    continue
                sym = symbol_by_key.get(str(payload.get("instrument_token") or ""))
                if sym is None:
                    continue
                ltp = float(payload.get("last_price") or 0.0)
                depth = payload.get("depth") or {}
                buy = depth.get("buy") or []
                sell = depth.get("sell") or []
                bid = float(buy[0].get("price") or 0.0) if buy else 0.0
                ask = float(sell[0].get("price") or 0.0) if sell else 0.0
                out[sym] = QuoteTick(
                    symbol=sym,
                    bid=bid,
                    ask=ask,
                    ltp=ltp,
                    tick_size=0.05,
                )
        return out

    async def ping(self) -> bool:
        if not self._access_token:
            return False
        try:
            res = await self._api_get(
                "/v2/market-quote/quotes",
                params={"instrument_key": _INDEX_KEYS["NIFTY"]},
            )
            return res.get("status") == "success"
        except Exception:
            return False
