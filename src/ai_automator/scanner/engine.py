"""Stage-1 F&O Scanner Engine orchestrating the 2-stage universe funnel."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import TYPE_CHECKING

import pandas as pd

from ai_automator.config import AppConfig
from ai_automator.data.events import EventCalendar
from ai_automator.data.provider import IST, MarketDataProvider, ensure_ist_datetime
from ai_automator.models import (
    CandidateBrief,
    MarketBreadth,
    ScanReport,
    UnderlyingUniverseItem,
    UniverseRadarRow,
)
from ai_automator.scanner.derivatives import analyze_derivatives
from ai_automator.scanner.expiry import select_valid_expiry
from ai_automator.scanner.liquidity import evaluate_liquidity_and_build_menu
from ai_automator.scanner.relative_strength import (
    analyze_relative_strength,
    compute_intraday_change_pct,
    compute_market_breadth,
)
from ai_automator.scanner.structure import analyze_mtf_structure

if TYPE_CHECKING:
    from ai_automator.charts.renderer import MTFChartRenderer


def _recent_ohlcv_rows(df: pd.DataFrame | None, n: int = 8) -> list[dict[str, object]]:
    if df is None or df.empty:
        return []
    rows: list[dict[str, object]] = []
    for idx, row in df.tail(n).iterrows():
        ts = idx.strftime("%H:%M") if hasattr(idx, "strftime") else str(idx)
        rows.append(
            {
                "t": ts,
                "o": round(float(row["open"]), 2),
                "h": round(float(row["high"]), 2),
                "l": round(float(row["low"]), 2),
                "c": round(float(row["close"]), 2),
                "v": int(float(row.get("volume", 0) or 0)),
            }
        )
    return rows


class FnOScannerEngine:
    """Scans all F&O underlyings, filters by option liquidity, and builds multimodal briefs."""

    def __init__(
        self,
        provider: MarketDataProvider,
        config: AppConfig,
        calendar: EventCalendar | None = None,
        chart_renderer: MTFChartRenderer | None = None,
    ) -> None:
        self.provider = provider
        self.config = config
        self.calendar = calendar or EventCalendar.from_yaml(config.storage.events_path)
        self.chart_renderer = chart_renderer

    async def _fetch_candles_map(
        self,
        symbol: str,
        as_of: datetime,
    ) -> dict[str, pd.DataFrame]:
        tfs = self.config.scanner.timeframes
        results = await asyncio.gather(
            *(self.provider.get_candles(symbol, tf, limit=200, as_of=as_of) for tf in tfs)
        )
        return dict(zip(tfs, results, strict=True))

    async def run_scan(
        self,
        as_of: datetime | None = None,
        render_charts: bool = True,
    ) -> ScanReport:
        now_ist = ensure_ist_datetime(as_of) if as_of is not None else datetime.now(tz=IST)
        universe = await self.provider.get_fno_universe()
        base_breadth = await self.provider.get_market_breadth(as_of=now_ist)

        candles_by_symbol: dict[str, dict[str, pd.DataFrame]] = {}
        changes_by_symbol: dict[str, float] = {}

        async def _load_symbol_candles(item: UnderlyingUniverseItem) -> None:
            cmap = await self._fetch_candles_map(item.symbol, now_ist)
            candles_by_symbol[item.symbol] = cmap
            m15 = cmap.get("15m")
            if m15 is None or m15.empty:
                m15 = cmap.get("5m", pd.DataFrame())
            changes_by_symbol[item.symbol] = compute_intraday_change_pct(m15, cmap.get("1d"))

        await asyncio.gather(*(_load_symbol_candles(item) for item in universe))

        breadth = compute_market_breadth(
            universe=universe,
            changes_by_symbol=changes_by_symbol,
            timestamp=now_ist,
            base_breadth=base_breadth,
        )

        nifty_1d = candles_by_symbol.get("NIFTY", {}).get("1d")
        weights = self.config.scanner.pillar_weights
        candidates: list[CandidateBrief] = []
        rejected_liquidity: dict[str, str] = {}
        universe_radar: list[UniverseRadarRow] = []

        for item in universe:
            cmap = candles_by_symbol.get(item.symbol, {})
            if not any(not df.empty for df in cmap.values()):
                rejected_liquidity[item.symbol] = "No candle data available"
                continue

            structure = analyze_mtf_structure(cmap, self.config.scanner)
            vwap_dist_atr: float | None = None
            if (
                structure.vwap is not None
                and structure.atr_15m is not None
                and structure.atr_15m > 0
            ):
                vwap_dist_atr = round(
                    (structure.spot_price - structure.vwap) / structure.atr_15m, 3
                )

            expiries = await self.provider.get_available_expiries(item.symbol, as_of=now_ist)
            expiry_choice = select_valid_expiry(
                item=item,
                available_expiries=expiries,
                today=now_ist.date(),
                config=self.config.expiry,
            )
            if expiry_choice is None:
                rejected_liquidity[item.symbol] = "No valid non-0DTE/non-roll expiry available"
                universe_radar.append(
                    UniverseRadarRow(
                        symbol=item.symbol,
                        sector=item.sector,
                        is_index=item.is_index,
                        intraday_change_pct=round(changes_by_symbol.get(item.symbol, 0.0), 3),
                        mtf_alignment=structure.mtf_alignment,
                        vwap_distance_atr=vwap_dist_atr,
                        rvol=structure.rvol_15m,
                        liquid=False,
                        composite_score=0.0,
                    )
                )
                continue

            selected_expiry, dte = expiry_choice
            chain = await self.provider.get_option_chain(
                item.symbol,
                expiry=selected_expiry,
                as_of=now_ist,
            )
            liq_result = evaluate_liquidity_and_build_menu(chain, self.config.liquidity)
            derivatives = analyze_derivatives(
                chain=chain,
                intraday_price_change_pct=changes_by_symbol.get(item.symbol, 0.0),
                candles_1d=candles_by_symbol.get(item.symbol, {}).get("1d"),
                now_ist=now_ist,
            )
            if not liq_result.passed:
                rejected_liquidity[item.symbol] = liq_result.reason
                universe_radar.append(
                    UniverseRadarRow(
                        symbol=item.symbol,
                        sector=item.sector,
                        is_index=item.is_index,
                        intraday_change_pct=round(changes_by_symbol.get(item.symbol, 0.0), 3),
                        mtf_alignment=structure.mtf_alignment,
                        vwap_distance_atr=vwap_dist_atr,
                        rvol=structure.rvol_15m,
                        pcr_oi=derivatives.pcr_oi,
                        liquid=False,
                        composite_score=0.0,
                    )
                )
                continue

            rel_strength = analyze_relative_strength(
                item=item,
                intraday_change_pct=changes_by_symbol.get(item.symbol, 0.0),
                breadth=breadth,
                candles_1d=cmap.get("1d"),
                nifty_1d=nifty_1d,
            )

            triggers = list(dict.fromkeys([*structure.triggers, *derivatives.triggers]))
            composite = (
                weights.structure * structure.score
                + weights.derivatives * derivatives.score
                + weights.relative_strength * rel_strength.score
            )
            if triggers:
                composite = min(100.0, composite + min(6.0, len(triggers) * 1.5))
            composite = round(composite, 2)

            events = self.calendar.get_relevant_events(
                symbol=item.symbol,
                on_date=now_ist.date(),
                lookahead_days=2,
            )

            brief = CandidateBrief(
                universe_item=item,
                selected_expiry=selected_expiry,
                dte=dte,
                structure=structure,
                derivatives=derivatives,
                relative_strength=rel_strength,
                liquidity=liq_result,
                composite_score=composite,
                triggers=triggers,
                upcoming_events=events,
            )
            candidates.append(brief)
            universe_radar.append(
                UniverseRadarRow(
                    symbol=item.symbol,
                    sector=item.sector,
                    is_index=item.is_index,
                    intraday_change_pct=round(changes_by_symbol.get(item.symbol, 0.0), 3),
                    mtf_alignment=structure.mtf_alignment,
                    vwap_distance_atr=vwap_dist_atr,
                    rvol=structure.rvol_15m,
                    pcr_oi=derivatives.pcr_oi,
                    liquid=True,
                    composite_score=composite,
                )
            )

        candidates.sort(key=lambda c: (c.composite_score, len(c.triggers)), reverse=True)
        radar_buckets = self._build_radar_buckets(candidates)
        shortlisted = self._select_diverse_shortlist(
            candidates, radar_buckets, self.config.scanner.top_n_candidates
        )

        for brief in shortlisted:
            cmap = candles_by_symbol.get(brief.universe_item.symbol, {})
            brief.recent_candles_1h = _recent_ohlcv_rows(cmap.get("1h"), n=10)
            brief.recent_candles_15m = _recent_ohlcv_rows(cmap.get("15m"), n=12)
            brief.recent_candles_5m = _recent_ohlcv_rows(cmap.get("5m"), n=15)
            if render_charts and self.chart_renderer is not None:
                png_path = self.chart_renderer.render_mtf_chart(
                    brief=brief,
                    candles_15m=cmap.get("15m", pd.DataFrame()),
                    candles_5m=cmap.get("5m", pd.DataFrame()),
                    as_of=now_ist,
                    candles_1h=cmap.get("1h", pd.DataFrame()),
                )
                if png_path is not None:
                    brief.chart_paths["mtf"] = str(png_path)

        return ScanReport(
            timestamp=now_ist,
            mode=self.provider.mode,
            breadth=breadth,
            universe_scanned=len(universe),
            liquidity_passed=len(candidates),
            shortlisted=shortlisted,
            rejected_liquidity=rejected_liquidity,
            radar_buckets=radar_buckets,
            universe_radar=universe_radar,
        )

    def _build_radar_buckets(self, candidates: list[CandidateBrief]) -> dict[str, list[str]]:
        indices = [c.universe_item.symbol for c in candidates if c.universe_item.is_index]

        momentum = [
            c.universe_item.symbol
            for c in sorted(
                candidates,
                key=lambda x: (
                    x.composite_score
                    + (10.0 if any("BOS" in t or "ORB" in t for t in x.triggers) else 0.0)
                ),
                reverse=True,
            )[:5]
        ]

        def _vwap_stretch(c: CandidateBrief) -> float:
            if c.structure.vwap and c.structure.atr_15m and c.structure.atr_15m > 0:
                return abs(c.structure.spot_price - c.structure.vwap) / c.structure.atr_15m
            return abs(c.relative_strength.rs_vs_nifty)

        mean_reversion = [
            c.universe_item.symbol
            for c in sorted(candidates, key=_vwap_stretch, reverse=True)[:5]
        ]

        def _range_pin_score(c: CandidateBrief) -> float:
            pin = 0.0
            if c.derivatives.max_pain and c.structure.spot_price > 0:
                dist = abs(c.structure.spot_price - c.derivatives.max_pain) / c.structure.spot_price
                pin = max(0.0, 20.0 - dist * 1000.0)
            align_bonus = 15.0 if c.structure.mtf_alignment in {"RANGE", "MIXED"} else 0.0
            return pin + align_bonus + (c.derivatives.score * 0.2)

        vol_squeeze_range = [
            c.universe_item.symbol
            for c in sorted(candidates, key=_range_pin_score, reverse=True)[:5]
        ]
        return {
            "indices": indices,
            "momentum_breakout": momentum,
            "mean_reversion": mean_reversion,
            "vol_squeeze_range": vol_squeeze_range,
        }

    def _select_diverse_shortlist(
        self,
        candidates: list[CandidateBrief],
        buckets: dict[str, list[str]],
        limit: int,
    ) -> list[CandidateBrief]:
        if len(candidates) <= limit:
            return candidates
        by_sym = {c.universe_item.symbol: c for c in candidates}
        picked: list[CandidateBrief] = []
        seen: set[str] = set()
        for bucket_name in ("indices", "momentum_breakout", "mean_reversion", "vol_squeeze_range"):
            for sym in buckets.get(bucket_name, []):
                if sym not in seen and sym in by_sym:
                    picked.append(by_sym[sym])
                    seen.add(sym)
                    break
                if len(picked) >= limit:
                    break
            if len(picked) >= limit:
                break
        for c in candidates:
            if len(picked) >= limit:
                break
            if c.universe_item.symbol not in seen:
                picked.append(c)
                seen.add(c.universe_item.symbol)
        return picked[:limit]

    async def inspect_symbol_brief(
        self,
        symbol: str,
        as_of: datetime | None = None,
        render_chart: bool = True,
        breadth: MarketBreadth | None = None,
    ) -> CandidateBrief | None:
        """Build a full 3-pillar CandidateBrief (+ MTF PNG) on demand for any F&O symbol."""
        now_ist = ensure_ist_datetime(as_of) if as_of is not None else datetime.now(tz=IST)
        universe = await self.provider.get_fno_universe()
        item = next((u for u in universe if u.symbol.upper() == symbol.upper()), None)
        if item is None:
            return None

        cmap = await self._fetch_candles_map(item.symbol, now_ist)
        if not any(not df.empty for df in cmap.values()):
            return None

        m15 = cmap.get("15m")
        if m15 is None or m15.empty:
            m15 = cmap.get("5m", pd.DataFrame())
        chg = compute_intraday_change_pct(m15, cmap.get("1d"))
        eff_breadth = breadth or MarketBreadth(timestamp=now_ist, nifty_change_pct=0.0)

        expiries = await self.provider.get_available_expiries(item.symbol, as_of=now_ist)
        expiry_choice = select_valid_expiry(
            item=item,
            available_expiries=expiries,
            today=now_ist.date(),
            config=self.config.expiry,
        )
        if expiry_choice is None:
            return None
        selected_expiry, dte = expiry_choice
        chain = await self.provider.get_option_chain(
            item.symbol, expiry=selected_expiry, as_of=now_ist
        )
        liq_result = evaluate_liquidity_and_build_menu(chain, self.config.liquidity)
        structure = analyze_mtf_structure(cmap, self.config.scanner)
        derivatives = analyze_derivatives(
            chain=chain,
            intraday_price_change_pct=chg,
            candles_1d=cmap.get("1d"),
            now_ist=now_ist,
        )
        rel_strength = analyze_relative_strength(
            item=item,
            intraday_change_pct=chg,
            breadth=eff_breadth,
            candles_1d=cmap.get("1d"),
        )
        triggers = list(dict.fromkeys([*structure.triggers, *derivatives.triggers]))
        weights = self.config.scanner.pillar_weights
        composite = round(
            min(
                100.0,
                weights.structure * structure.score
                + weights.derivatives * derivatives.score
                + weights.relative_strength * rel_strength.score
                + (min(6.0, len(triggers) * 1.5) if triggers else 0.0),
            ),
            2,
        )
        events = self.calendar.get_relevant_events(
            symbol=item.symbol, on_date=now_ist.date(), lookahead_days=2
        )
        brief = CandidateBrief(
            universe_item=item,
            selected_expiry=selected_expiry,
            dte=dte,
            structure=structure,
            derivatives=derivatives,
            relative_strength=rel_strength,
            liquidity=liq_result,
            composite_score=composite,
            triggers=triggers,
            upcoming_events=events,
            recent_candles_1h=_recent_ohlcv_rows(cmap.get("1h"), n=10),
            recent_candles_15m=_recent_ohlcv_rows(cmap.get("15m"), n=12),
            recent_candles_5m=_recent_ohlcv_rows(cmap.get("5m"), n=15),
        )
        if render_chart and self.chart_renderer is not None:
            png_path = self.chart_renderer.render_mtf_chart(
                brief=brief,
                candles_15m=cmap.get("15m", pd.DataFrame()),
                candles_5m=cmap.get("5m", pd.DataFrame()),
                as_of=now_ist,
                candles_1h=cmap.get("1h", pd.DataFrame()),
            )
            if png_path is not None:
                brief.chart_paths["mtf"] = str(png_path)
        return brief
