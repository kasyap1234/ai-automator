"""Realistic Indian NSE F&O options statutory cost & brokerage model."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ai_automator.execution_models import ExecutionReport, OrderSide, TradePlan


class NSEOptionsCostModel(BaseModel):
    """Standard discount-broker + NSE statutory charges for Indian equity/index options."""

    brokerage_per_order_inr: float = Field(default=20.0, ge=0.0)
    # 0.15% on SELL option premium from 2026-04-01 (Finance Act 2026; was 0.10%). Backtests
    # apply today's rate to all history: on the live book it costs ~0.1-0.8 pts/yr.
    stt_sell_pct: float = Field(default=0.0015, ge=0.0)
    exchange_txn_pct: float = Field(default=0.0003503, ge=0.0)  # 0.03503% NSE options txn
    sebi_pct: float = Field(default=0.000001, ge=0.0)  # Rs 10 / crore
    stamp_duty_buy_pct: float = Field(default=0.00003, ge=0.0)  # 0.003% on BUY turnover
    gst_pct: float = Field(default=0.18, ge=0.0)  # 18% GST on brokerage + txn + SEBI


def compute_leg_charges_inr(
    side: OrderSide,
    price: float,
    qty: int,
    model: NSEOptionsCostModel | None = None,
) -> float:
    """Compute total brokerage, STT, exchange txn, SEBI, stamp duty, and GST for one fill."""
    if qty <= 0 or price <= 0:
        return 0.0
    cfg = model or NSEOptionsCostModel()
    turnover = price * qty
    brokerage = cfg.brokerage_per_order_inr
    stt = turnover * cfg.stt_sell_pct if side == OrderSide.SELL else 0.0
    exch_txn = turnover * cfg.exchange_txn_pct
    sebi = turnover * cfg.sebi_pct
    stamp = turnover * cfg.stamp_duty_buy_pct if side == OrderSide.BUY else 0.0
    gst = (brokerage + exch_txn + sebi) * cfg.gst_pct
    return round(brokerage + stt + exch_txn + sebi + stamp + gst, 2)


def compute_report_charges_inr(
    report: ExecutionReport,
    model: NSEOptionsCostModel | None = None,
) -> float:
    """Sum statutory charges across all filled legs (and any auto-unwinds) in a report."""
    total = 0.0
    for leg in (*report.leg_results, *report.unwind_results):
        if leg.filled_qty > 0 and leg.avg_price > 0:
            total += compute_leg_charges_inr(
                side=leg.side,
                price=leg.avg_price,
                qty=leg.filled_qty,
                model=model,
            )
    return round(total, 2)


def estimate_plan_roundtrip_charges_inr(
    plan: TradePlan,
    lots: int,
    model: NSEOptionsCostModel | None = None,
) -> float:
    """Estimate round-trip (entry + exit) statutory charges & brokerage for a TradePlan."""
    if lots <= 0:
        return 0.0
    total = 0.0
    for leg in plan.legs:
        qty = leg.lot_size * leg.ratio * lots
        px = leg.reference_price
        if qty <= 0 or px <= 0:
            continue
        exit_side = OrderSide.SELL if leg.side == OrderSide.BUY else OrderSide.BUY
        total += compute_leg_charges_inr(leg.side, px, qty, model)
        total += compute_leg_charges_inr(exit_side, px, qty, model)
    return round(total, 2)
