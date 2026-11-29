"""Dual-panel MTF candlestick chart renderer using headless mplfinance."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd

from ai_automator.config import ChartsConfig
from ai_automator.models import CandidateBrief


def _prepare_ohlcv(df: pd.DataFrame, tail_n: int) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    work = df.tail(tail_n).copy()
    work = work.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    cols = ["Open", "High", "Low", "Close", "Volume"]
    for c in cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work[cols].dropna(subset=["Open", "High", "Low", "Close"])
    work["Volume"] = work["Volume"].fillna(0.0)
    return work


def _visible_levels(
    brief: CandidateBrief,
    low_bound: float,
    high_bound: float,
) -> list[tuple[str, float, str]]:
    candidates: list[tuple[str, float | None, str]] = [
        ("VWAP", brief.structure.vwap, "#38bdf8"),
        ("PDH", brief.structure.pdh, "#f59e0b"),
        ("PDL", brief.structure.pdl, "#f59e0b"),
        ("ORB-H", brief.structure.orb_high, "#a855f7"),
        ("ORB-L", brief.structure.orb_low, "#a855f7"),
        (
            "CALL-WALL",
            brief.derivatives.call_oi_wall.strike if brief.derivatives.call_oi_wall else None,
            "#ef4444",
        ),
        (
            "PUT-WALL",
            brief.derivatives.put_oi_wall.strike if brief.derivatives.put_oi_wall else None,
            "#22c55e",
        ),
    ]
    visible: list[tuple[str, float, str]] = []
    for label, price, color in candidates:
        if price is not None and low_bound <= price <= high_bound:
            visible.append((label, float(price), color))
    return visible


class MTFChartRenderer:
    """Renders dual-panel 15m + 5m candlestick PNGs annotated with key F&O levels."""

    def __init__(self, config: ChartsConfig) -> None:
        self.config = config
        self.base_dir = Path(config.output_dir)

    def render_mtf_chart(
        self,
        brief: CandidateBrief,
        candles_15m: pd.DataFrame,
        candles_5m: pd.DataFrame,
        as_of: datetime,
        candles_1h: pd.DataFrame | None = None,
    ) -> Path | None:
        df15 = _prepare_ohlcv(candles_15m, self.config.lookback_15m)
        df5 = _prepare_ohlcv(candles_5m, self.config.lookback_5m)
        df1h = _prepare_ohlcv(candles_1h, 48) if candles_1h is not None else pd.DataFrame()
        if df15.empty and df5.empty:
            return None
        if df15.empty:
            df15 = df5
        if df5.empty:
            df5 = df15

        out_dir = self.base_dir / as_of.strftime("%Y-%m-%d")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{brief.universe_item.symbol}_{as_of.strftime('%H%M')}.png"

        has_1h = not df1h.empty
        has_oi = bool(brief.liquidity.liquid_menu)

        if has_1h or has_oi:
            fig = mpf.figure(style=self.config.style, figsize=(16, 10.5))
            gs = fig.add_gridspec(
                4, 2, height_ratios=[2.6, 0.7, 2.6, 0.7], hspace=0.22, wspace=0.14
            )
            ax15_p = fig.add_subplot(gs[0, 0])
            ax15_v = fig.add_subplot(gs[1, 0], sharex=ax15_p)
            ax5_p = fig.add_subplot(gs[0, 1])
            ax5_v = fig.add_subplot(gs[1, 1], sharex=ax5_p)

            mpf.plot(df15, type="candle", ax=ax15_p, volume=ax15_v, show_nontrading=False)
            mpf.plot(df5, type="candle", ax=ax5_p, volume=ax5_v, show_nontrading=False)

            panels: list[tuple[plt.Axes, pd.DataFrame, str]] = [
                (ax15_p, df15, "15m Market Structure"),
                (ax5_p, df5, "5m Execution View"),
            ]
            if has_1h:
                ax1h_p = fig.add_subplot(gs[2, 0])
                ax1h_v = fig.add_subplot(gs[3, 0], sharex=ax1h_p)
                mpf.plot(df1h, type="candle", ax=ax1h_p, volume=ax1h_v, show_nontrading=False)
                panels.append((ax1h_p, df1h, "1h Higher-Timeframe Structure"))

            if has_oi:
                ax_oi = fig.add_subplot(gs[2:, 1])
                self._plot_oi_profile(ax_oi, brief)
        else:
            fig = mpf.figure(style=self.config.style, figsize=(15, 7.5))
            gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.0], hspace=0.08, wspace=0.14)
            ax15_p = fig.add_subplot(gs[0, 0])
            ax15_v = fig.add_subplot(gs[1, 0], sharex=ax15_p)
            ax5_p = fig.add_subplot(gs[0, 1])
            ax5_v = fig.add_subplot(gs[1, 1], sharex=ax5_p)

            mpf.plot(df15, type="candle", ax=ax15_p, volume=ax15_v, show_nontrading=False)
            mpf.plot(df5, type="candle", ax=ax5_p, volume=ax5_v, show_nontrading=False)
            panels = [
                (ax15_p, df15, "15m Market Structure"),
                (ax5_p, df5, "5m Execution View"),
            ]

        pad_pct = self.config.level_visibility_pct / 100.0
        for ax, df_panel, title in panels:
            p_min = float(df_panel["Low"].min()) * (1.0 - pad_pct)
            p_max = float(df_panel["High"].max()) * (1.0 + pad_pct)
            for label, price, color in _visible_levels(brief, p_min, p_max):
                ax.axhline(price, color=color, linestyle="--", linewidth=0.9, alpha=0.85)
                ax.text(
                    0.01,
                    price,
                    f" {label} ({price:.1f})",
                    transform=ax.get_yaxis_transform(),
                    color=color,
                    fontsize=7.5,
                    va="bottom",
                    fontweight="bold",
                )
            ax.set_title(title, fontsize=10, pad=6)

        pcr_txt = (
            f"{brief.derivatives.pcr_oi:.2f}"
            if brief.derivatives.pcr_oi is not None
            else "N/A"
        )
        trig_txt = ", ".join(brief.triggers[:4]) if brief.triggers else "NONE"
        fig.suptitle(
            (
                f"{brief.universe_item.symbol} | Spot: {brief.structure.spot_price:.2f} | "
                f"Align: {brief.structure.mtf_alignment} | RS(Nifty): "
                f"{brief.relative_strength.rs_vs_nifty:+.2f}% | PCR: {pcr_txt} | "
                f"Score: {brief.composite_score:.1f} | Triggers: {trig_txt}"
            ),
            fontsize=11,
            fontweight="bold",
            y=0.98,
        )
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        return out_path

    @staticmethod
    def _plot_oi_profile(ax: plt.Axes, brief: CandidateBrief) -> None:
        ce_by_strike: dict[float, int] = {}
        pe_by_strike: dict[float, int] = {}
        for c in brief.liquidity.liquid_menu:
            if c.option_type.value == "CE":
                ce_by_strike[c.strike] = ce_by_strike.get(c.strike, 0) + c.oi
            else:
                pe_by_strike[c.strike] = pe_by_strike.get(c.strike, 0) + c.oi
        strikes = sorted(set(ce_by_strike) | set(pe_by_strike))
        if not strikes:
            ax.set_title("Option OI Profile (No Data)", fontsize=10)
            return
        y_pos = list(range(len(strikes)))
        ce_vals = [ce_by_strike.get(s, 0) / 1000.0 for s in strikes]
        pe_vals = [pe_by_strike.get(s, 0) / 1000.0 for s in strikes]
        h = 0.38
        ax.barh([y + h / 2 for y in y_pos], ce_vals, height=h, color="#ef4444", label="Call OI (k)")
        ax.barh([y - h / 2 for y in y_pos], pe_vals, height=h, color="#22c55e", label="Put OI (k)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{s:.0f}" for s in strikes], fontsize=8)
        ax.set_xlabel("Open Interest (thousands)", fontsize=8.5)
        ax.set_title(
            f"Option OI by Strike (Spot {brief.structure.spot_price:.0f} | "
            f"MaxPain {brief.derivatives.max_pain or 0:.0f})",
            fontsize=10,
            pad=6,
        )
        ax.legend(loc="best", fontsize=8)
        ax.grid(axis="x", alpha=0.25)
