"""Read-only F&O research tools for active AI market investigation."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai_automator.config import AppConfig
from ai_automator.models import CandidateBrief, ScanReport
from ai_automator.scanner.derivatives import analyze_derivatives
from ai_automator.scanner.engine import FnOScannerEngine
from ai_automator.scanner.expiry import select_valid_expiry
from ai_automator.scanner.liquidity import evaluate_liquidity_and_build_menu


class ToolCallArguments(BaseModel):
    symbol: str | None = None
    sector: str | None = None
    timeframe: Literal["1d", "1h", "15m", "5m"] | None = None
    limit: int | None = None
    min_change_pct: float | None = None
    max_change_pct: float | None = None
    liquid_only: bool | None = None


class ToolCallRequest(BaseModel):
    tool: Literal[
        "inspect_symbol",
        "get_sector_peers",
        "compare_expiries",
        "get_recent_candles",
        "search_universe",
    ]
    arguments: ToolCallArguments = Field(default_factory=ToolCallArguments)


class ToolCallResult(BaseModel):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    data: dict[str, Any] = Field(default_factory=dict)
    chart_paths: list[str] = Field(default_factory=list)


class ResearchToolbox:
    """Executes bounded read-only F&O queries & caches discovered CandidateBriefs."""

    def __init__(
        self,
        scanner: FnOScannerEngine,
        config: AppConfig,
        scan_report: ScanReport,
        as_of: datetime,
    ) -> None:
        self.scanner = scanner
        self.config = config
        self.scan_report = scan_report
        self.as_of = as_of
        self.discovered_briefs: dict[str, CandidateBrief] = {
            b.universe_item.symbol: b for b in scan_report.shortlisted
        }

    async def execute(self, call: ToolCallRequest) -> ToolCallResult:
        args = call.arguments.model_dump(exclude_none=True)
        if call.tool == "inspect_symbol":
            return await self._inspect_symbol(str(args.get("symbol", "")))
        if call.tool == "get_sector_peers":
            return await self._get_sector_peers(str(args.get("sector", "")))
        if call.tool == "compare_expiries":
            return await self._compare_expiries(str(args.get("symbol", "")))
        if call.tool == "get_recent_candles":
            return await self._get_recent_candles(
                symbol=str(args.get("symbol", "")),
                timeframe=str(args.get("timeframe", "1h")),
                limit=int(args.get("limit", 15)),
            )
        if call.tool == "search_universe":
            return await self._search_universe(
                sector=args.get("sector"),
                min_change_pct=args.get("min_change_pct"),
                max_change_pct=args.get("max_change_pct"),
                liquid_only=bool(args.get("liquid_only", True)),
                limit=int(args.get("limit", 10)),
            )
        return ToolCallResult(
            tool=call.tool,
            arguments=args,
            data={"error": f"Unknown tool {call.tool}"},
        )

    async def _inspect_symbol(self, symbol: str) -> ToolCallResult:
        sym = symbol.strip().upper()
        if not sym:
            return ToolCallResult(
                tool="inspect_symbol", arguments={"symbol": symbol}, data={"error": "Empty symbol"}
            )
        brief = self.discovered_briefs.get(sym)
        if brief is None:
            brief = await self.scanner.inspect_symbol_brief(
                sym,
                as_of=self.as_of,
                render_chart=True,
                breadth=self.scan_report.breadth,
            )
            if brief is not None and brief.liquidity.passed:
                self.discovered_briefs[sym] = brief
        if brief is None:
            return ToolCallResult(
                tool="inspect_symbol",
                arguments={"symbol": sym},
                data={"error": f"Symbol {sym} not found or lacks valid F&O data"},
            )
        charts = [p for p in brief.chart_paths.values() if p]
        return ToolCallResult(
            tool="inspect_symbol",
            arguments={"symbol": sym},
            chart_paths=charts,
            data={
                "symbol": brief.universe_item.symbol,
                "sector": brief.universe_item.sector,
                "spot_price": brief.structure.spot_price,
                "selected_expiry": brief.selected_expiry.isoformat(),
                "dte": brief.dte,
                "liquidity_passed": brief.liquidity.passed,
                "liquidity_reason": brief.liquidity.reason,
                "mtf_alignment": brief.structure.mtf_alignment,
                "triggers": brief.triggers,
                "pcr_oi": brief.derivatives.pcr_oi,
                "max_pain": brief.derivatives.max_pain,
                "atm_iv": brief.derivatives.atm_iv,
                "composite_score": brief.composite_score,
                "liquid_menu_symbols": [c.symbol for c in brief.liquidity.liquid_menu],
            },
        )

    async def _get_sector_peers(self, sector: str) -> ToolCallResult:
        sec_upper = sector.strip().upper()
        peers = [
            row.model_dump(mode="json")
            for row in self.scan_report.universe_radar
            if row.sector.upper() == sec_upper
        ]
        return ToolCallResult(
            tool="get_sector_peers",
            arguments={"sector": sec_upper},
            data={"sector": sec_upper, "peers": peers},
        )

    async def _compare_expiries(self, symbol: str) -> ToolCallResult:
        sym = symbol.strip().upper()
        universe = await self.scanner.provider.get_fno_universe()
        item = next((u for u in universe if u.symbol.upper() == sym), None)
        if item is None:
            return ToolCallResult(
                tool="compare_expiries",
                arguments={"symbol": sym},
                data={"error": f"Symbol {sym} not in universe"},
            )
        expiries = await self.scanner.provider.get_available_expiries(sym, as_of=self.as_of)
        comparisons: list[dict[str, Any]] = []
        for exp in expiries:
            dte = (exp - self.as_of.date()).days
            if dte < 0:
                continue
            valid = select_valid_expiry(item, [exp], self.as_of.date(), self.config.expiry)
            chain = await self.scanner.provider.get_option_chain(sym, exp, as_of=self.as_of)
            if chain is None:
                continue
            deriv = analyze_derivatives(chain)
            liq = evaluate_liquidity_and_build_menu(chain, self.config.liquidity)
            comparisons.append(
                {
                    "expiry": exp.isoformat(),
                    "dte": dte,
                    "allowed_by_0dte_rule": valid is not None,
                    "liquid": liq.passed,
                    "atm_strike": liq.atm_strike,
                    "atm_iv": deriv.atm_iv,
                    "pcr_oi": deriv.pcr_oi,
                    "max_pain": deriv.max_pain,
                }
            )
        return ToolCallResult(
            tool="compare_expiries",
            arguments={"symbol": sym},
            data={"symbol": sym, "expiries": comparisons},
        )

    async def _get_recent_candles(
        self,
        symbol: str,
        timeframe: str = "1h",
        limit: int = 15,
    ) -> ToolCallResult:
        sym = symbol.strip().upper()
        df = await self.scanner.provider.get_candles(
            sym, timeframe=timeframe, limit=limit, as_of=self.as_of
        )
        bars = [
            {
                "ts": idx.isoformat(),
                "o": round(float(r["open"]), 2),
                "h": round(float(r["high"]), 2),
                "l": round(float(r["low"]), 2),
                "c": round(float(r["close"]), 2),
                "v": int(r["volume"]),
            }
            for idx, r in df.tail(limit).iterrows()
        ]
        return ToolCallResult(
            tool="get_recent_candles",
            arguments={"symbol": sym, "timeframe": timeframe, "limit": limit},
            data={"symbol": sym, "timeframe": timeframe, "bars": bars},
        )

    async def _search_universe(
        self,
        sector: str | None = None,
        min_change_pct: float | None = None,
        max_change_pct: float | None = None,
        liquid_only: bool = True,
        limit: int = 10,
    ) -> ToolCallResult:
        matches = []
        for row in self.scan_report.universe_radar:
            if liquid_only and not row.liquid:
                continue
            if sector and row.sector.upper() != str(sector).strip().upper():
                continue
            if min_change_pct is not None and row.intraday_change_pct < float(min_change_pct):
                continue
            if max_change_pct is not None and row.intraday_change_pct > float(max_change_pct):
                continue
            matches.append(row.model_dump(mode="json"))
        matches.sort(key=lambda r: r["composite_score"], reverse=True)
        return ToolCallResult(
            tool="search_universe",
            arguments={
                "sector": sector,
                "min_change_pct": min_change_pct,
                "max_change_pct": max_change_pct,
                "liquid_only": liquid_only,
            },
            data={"matches": matches[:limit]},
        )
