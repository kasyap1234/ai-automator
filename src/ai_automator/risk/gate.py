"""Pure-Python deterministic Risk Gate enforcing all trading, sizing, and compliance rules."""

from __future__ import annotations

from datetime import datetime, time, timedelta

from ai_automator.config import CollateralConfig, ExecutionConfig, RiskConfig
from ai_automator.execution.costs import estimate_plan_roundtrip_charges_inr
from ai_automator.execution_models import (
    AccountMarginSnapshot,
    ActivePosition,
    DailyRiskState,
    OrderSide,
    RiskVerdict,
    TradeAction,
    TradePlan,
)
from ai_automator.risk.collateral import (
    calculate_defined_risk_lots,
    compute_collateral_summary,
    compute_defined_risk_and_reward,
)
from ai_automator.risk.stress import max_lots_within_cap, plan_stress_legs, side_losses

INDEX_CORRELATION_BUCKET = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX"}


def _parse_hhmm(value: str) -> time:
    hh, mm = value.strip().split(":")
    return time(hour=int(hh), minute=int(mm))


class RiskGate:
    """Non-LLM deterministic risk engine gating every entry and updating daily state."""

    def __init__(
        self,
        risk_cfg: RiskConfig,
        collateral_cfg: CollateralConfig,
        execution_cfg: ExecutionConfig,
    ) -> None:
        self.risk_cfg = risk_cfg
        self.collateral_cfg = collateral_cfg
        self.execution_cfg = execution_cfg
        self._entry_start = _parse_hhmm(risk_cfg.entry_start_ist)
        self._entry_end = _parse_hhmm(risk_cfg.entry_end_ist)
        self._swing_start = _parse_hhmm(risk_cfg.swing_entry_start_ist)
        self._swing_end = _parse_hhmm(risk_cfg.swing_entry_end_ist)

    def evaluate_entry(
        self,
        plan: TradePlan,
        account: AccountMarginSnapshot,
        state: DailyRiskState,
        active_positions: list[ActivePosition],
        now_ist: datetime,
        pending_symbols: set[str] | None = None,
    ) -> RiskVerdict:
        """Evaluate all 10 deterministic risk and compliance checks."""
        reasons: list[str] = []
        warnings: list[str] = []

        # 1. Entry action check
        if plan.action in {TradeAction.NO_TRADE, TradeAction.MANAGE, TradeAction.EXIT}:
            reasons.append(f"Action {plan.action.value} is not an entry plan")
            return RiskVerdict(approved=False, reasons=reasons)

        # Collateral & capital summary
        col = compute_collateral_summary(
            snapshot=account,
            collateral_cfg=self.collateral_cfg,
            max_util_pct=self.risk_cfg.max_collateral_utilization_pct,
        )
        if not col.meets_50_50_rule:
            warnings.append(
                f"Cash-equivalent ratio {col.cash_equivalent_ratio:.3f} below 0.500"
            )

        # 2. Kill-switch & daily drawdown check
        drawdown_inr = (
            max(0.0, -state.realized_pnl_inr)
            + max(0.0, -state.unrealized_pnl_inr)
            + max(0.0, -state.advisory_unrealized_pnl_inr)
        )
        max_dd_inr = col.total_effective_capital_inr * (
            self.risk_cfg.max_daily_drawdown_pct / 100.0
        )
        if state.kill_switch_active:
            reasons.append(
                f"Daily kill-switch active: {state.kill_switch_reason or 'drawdown limit hit'}"
            )
        elif col.total_effective_capital_inr <= 0 or drawdown_inr >= max_dd_inr:
            reasons.append(
                f"Daily drawdown INR {drawdown_inr:.0f} reached limit {max_dd_inr:.0f}"
            )

        # 3. Entry time window (intraday MIS vs positional NRML)
        now_t = now_ist.timetz().replace(tzinfo=None)
        is_swing = plan.product == "NRML"
        if is_swing:
            start, end = self._swing_start, self._swing_end
        else:
            start, end = self._entry_start, self._entry_end
        if not (start <= now_t <= end):
            reasons.append(
                f"Current time {now_t.strftime('%H:%M')} outside "
                f"{'swing ' if is_swing else ''}entry window "
                f"{start.strftime('%H:%M')}-{end.strftime('%H:%M')}"
            )
        if is_swing:
            n_swing = sum(
                1 for p in active_positions if p.status == "OPEN" and p.product == "NRML"
            )
            if n_swing >= self.risk_cfg.max_swing_positions:
                reasons.append(
                    f"Max swing positions ({self.risk_cfg.max_swing_positions}) reached"
                )

        # 4. Consecutive-loss global pause & size multiplier
        size_mult = 1.0
        if state.global_pause_until is not None and now_ist < state.global_pause_until:
            reasons.append(
                f"Global consecutive-loss pause active until "
                f"{state.global_pause_until.strftime('%H:%M')}"
            )
        elif state.consecutive_losses >= self.risk_cfg.consecutive_loss_trigger:
            size_mult = self.risk_cfg.consecutive_loss_size_multiplier
            warnings.append(
                f"Size multiplier {size_mult}x applied after "
                f"{state.consecutive_losses} consecutive losses"
            )

        # 5. Duplicate-order / active-symbol lock
        open_positions = [p for p in active_positions if p.status == "OPEN"]
        # an intraday and a positional book may coexist on one underlying; lock per product
        open_symbols = {
            p.underlying
            for p in open_positions
            if p.product == plan.product and p.book == plan.book
        }
        if plan.underlying in open_symbols or (
            pending_symbols is not None and plan.underlying in pending_symbols
        ):
            reasons.append(
                f"Duplicate/active lock: position already open or pending for {plan.underlying}"
            )

        # 6. Per-symbol cooldown & max attempts/day
        cd_until = state.symbol_cooldown_until.get(plan.underlying)
        if cd_until is not None and now_ist < cd_until:
            reasons.append(
                f"{plan.underlying} in cooldown until {cd_until.strftime('%H:%M')}"
            )
        attempts = state.symbol_attempts.get(plan.underlying, 0)
        if attempts >= self.risk_cfg.max_attempts_per_symbol_per_day:
            reasons.append(
                f"{plan.underlying} reached max {self.risk_cfg.max_attempts_per_symbol_per_day} "
                "attempts today"
            )
        if self.risk_cfg.max_trades_per_day > 0:
            total_today = sum(state.symbol_attempts.values()) + len(open_positions)
            if total_today >= self.risk_cfg.max_trades_per_day:
                reasons.append(
                    f"Daily trade cap ({self.risk_cfg.max_trades_per_day}) reached"
                )

        # 7. Max concurrent trades & sector/index correlation cap
        if len(open_positions) >= self.risk_cfg.max_concurrent_trades:
            reasons.append(
                f"Max concurrent trades ({self.risk_cfg.max_concurrent_trades}) reached"
            )

        plan_is_idx = plan.is_index or plan.underlying in INDEX_CORRELATION_BUCKET
        if plan_is_idx:
            corr_count = sum(
                1 for p in open_positions if p.is_index or p.underlying in INDEX_CORRELATION_BUCKET
            )
            corr_label = "INDEX"
        else:
            corr_count = sum(
                1
                for p in open_positions
                if not (p.is_index or p.underlying in INDEX_CORRELATION_BUCKET)
                and p.sector == plan.sector
            )
            corr_label = f"sector={plan.sector}"
        if corr_count >= self.risk_cfg.max_correlated_positions:
            reasons.append(
                f"Correlation cap ({self.risk_cfg.max_correlated_positions}) "
                f"reached for {corr_label}"
            )

        # 8. Defined-risk naked-short prohibition & spread validation
        if any(not (0 < leg.bid <= leg.ask) for leg in plan.legs):
            reasons.append("Entry requires positive, non-crossed bid/ask quotes on every leg")
        risk_per_lot = 0.0
        reward_per_lot = 0.0
        naked = plan.naked_risk_per_unit is not None
        if naked and plan.strategy not in self.risk_cfg.naked_strategies:
            reasons.append(
                f"Naked (undefined-risk) plan from {plan.strategy or 'unknown strategy'} is not "
                "allowed (risk.naked_strategies)"
            )
        try:
            risk_per_lot, reward_per_lot = compute_defined_risk_and_reward(plan)
        except ValueError as exc:
            reasons.append(f"Defined-risk validation failed: {exc}")

        # 9. Minimum Risk-to-Reward check
        computed_rr: float | None = None
        if risk_per_lot > 0:
            structural_rr = round(reward_per_lot / risk_per_lot, 3)
            computed_rr = structural_rr

            if (
                plan.action == TradeAction.BUY_OPTION
                and (
                    plan.invalidation_price_low is not None
                    or plan.invalidation_price_high is not None
                )
                and plan.target_underlying_price is not None
                and plan.estimated_risk_per_unit is not None
                and plan.estimated_reward_per_unit is not None
                and plan.legs
            ):
                min_plausible_stop = 0.08 * plan.legs[0].reference_price
                eff_unit_risk = max(min_plausible_stop, plan.estimated_risk_per_unit)
                if eff_unit_risk > 0:
                    planned_rr = round(plan.estimated_reward_per_unit / eff_unit_risk, 3)
                    computed_rr = max(structural_rr, planned_rr)
            elif plan.action == TradeAction.DEBIT_SPREAD and len(plan.legs) == 2:
                buys = [leg for leg in plan.legs if leg.side == OrderSide.BUY]
                sells = [leg for leg in plan.legs if leg.side == OrderSide.SELL]
                if len(buys) == 1 and len(sells) == 1:
                    width = abs(buys[0].strike - sells[0].strike)
                    max_profit = max(0.0, width * buys[0].lot_size * buys[0].ratio - risk_per_lot)
                    if risk_per_lot > 0:
                        expiry_rr = round(max_profit / risk_per_lot, 3)
                        computed_rr = max(structural_rr, expiry_rr)

            credit_actions = {
                TradeAction.CREDIT_SPREAD,
                TradeAction.IRON_FLY,
                TradeAction.IRON_CONDOR,
            }
            min_rr = (
                self.risk_cfg.min_credit_risk_reward
                if plan.action in credit_actions or naked
                else self.risk_cfg.min_risk_reward
            )
            if computed_rr < min_rr:
                reasons.append(
                    f"Risk:Reward {computed_rr:.3f} below minimum {min_rr:.3f}"
                )

        # 10. Collateral headroom, lot sizing & SEBI MPP check
        if not (0.5 <= self.execution_cfg.market_protection_pct <= 5.0):
            reasons.append("SEBI market_protection_pct must be between 0.5% and 5.0%")

        effective_size_mult = size_mult * plan.position_size_scale
        if plan.position_size_scale < 1.0:
            warnings.append(
                f"AI conviction size scale {plan.position_size_scale:.2f}x applied"
            )

        approved_lots, max_loss_cap, est_margin = calculate_defined_risk_lots(
            total_effective_capital_inr=col.total_effective_capital_inr,
            headroom_margin_inr=col.headroom_margin_inr,
            max_risk_per_trade_pct=self.risk_cfg.max_risk_per_trade_pct,
            risk_per_lot_inr=risk_per_lot,
            margin_per_lot_inr=plan.estimated_margin_per_lot_inr,
            lots_cap=plan.lots_cap,
            size_multiplier=effective_size_mult,
        )
        one_lot_cap = col.total_effective_capital_inr * (
            self.risk_cfg.min_one_lot_max_risk_pct / 100.0
        )
        if (
            approved_lots < 1
            and 0 < risk_per_lot <= one_lot_cap
            and plan.estimated_margin_per_lot_inr <= col.headroom_margin_inr
        ):
            approved_lots = 1
            max_loss_cap = round(risk_per_lot, 2)
            est_margin = round(plan.estimated_margin_per_lot_inr, 2)
            budget = col.total_effective_capital_inr * (
                self.risk_cfg.max_risk_per_trade_pct / 100.0
            ) * effective_size_mult
            warnings.append(
                f"MIN_LOT: 1 lot risks INR {risk_per_lot:.0f}, above this strategy's "
                f"INR {budget:.0f} budget (capped at "
                f"{self.risk_cfg.min_one_lot_max_risk_pct:g}% of capital)"
            )
        # 11. Portfolio crash cap: all open structures + this one, losing together if the
        # market gaps through every strike on one side (see risk/stress.py)
        crash_pct = self.risk_cfg.max_crash_loss_pct
        if naked and approved_lots >= 1 and plan.legs:
            gap = self.risk_cfg.crash_gap_pct
            d, u = side_losses(plan_stress_legs(plan, approved_lots), gap)
            warnings.append(
                f"NAKED: loss is not capped. A {gap:g}% gap past a short strike loses about "
                f"INR {max(d, u):,.0f}; the stop at INR {max_loss_cap:,.0f} assumes it fills"
            )
        if crash_pct > 0 and approved_lots >= 1 and plan.legs and not naked:
            cap_inr = col.total_effective_capital_inr * crash_pct / 100.0
            fit, book, per_lot = max_lots_within_cap(
                plan, active_positions, cap_inr, approved_lots
            )
            if fit < approved_lots:
                side = "down" if per_lot[0] >= per_lot[1] else "up"
                have = book[0] if side == "down" else book[1]
                add = per_lot[0] if side == "down" else per_lot[1]
                if fit < 1:
                    reasons.append(
                        f"Crash cap: open book already loses INR {have:,.0f} on a gap {side}; "
                        f"1 lot adds INR {add:,.0f}, over the INR {cap_inr:,.0f} "
                        f"({crash_pct:g}%) limit"
                    )
                else:
                    warnings.append(
                        f"CRASH_CAP: lots cut {approved_lots}->{fit} (gap {side} loss "
                        f"INR {have + add * fit:,.0f} of INR {cap_inr:,.0f} limit)"
                    )
                    scale = fit / approved_lots
                    approved_lots = fit
                    max_loss_cap = round(max_loss_cap * scale, 2)
                    est_margin = round(est_margin * scale, 2)

        if risk_per_lot > 0 and approved_lots < 1:
            reasons.append(
                "Insufficient risk budget or collateral headroom for even 1 lot "
                f"(risk/lot={risk_per_lot:.0f}, "
                f"margin/lot={plan.estimated_margin_per_lot_inr:.0f}, "
                f"headroom={col.headroom_margin_inr:.0f})"
            )
        elif approved_lots >= 1 and reward_per_lot > 0:
            effective_reward_per_lot = reward_per_lot
            if plan.action == TradeAction.DEBIT_SPREAD and len(plan.legs) == 2:
                buys = [leg for leg in plan.legs if leg.side == OrderSide.BUY]
                sells = [leg for leg in plan.legs if leg.side == OrderSide.SELL]
                if len(buys) == 1 and len(sells) == 1:
                    width = abs(buys[0].strike - sells[0].strike)
                    expiry_max_profit_per_lot = max(
                        0.0, width * buys[0].lot_size * buys[0].ratio - risk_per_lot
                    )
                    effective_reward_per_lot = max(reward_per_lot, expiry_max_profit_per_lot)
            total_expected_reward = effective_reward_per_lot * approved_lots
            est_charges = estimate_plan_roundtrip_charges_inr(plan, lots=approved_lots)
            if total_expected_reward > 0:
                charge_pct = (est_charges / total_expected_reward) * 100.0
                if charge_pct > self.risk_cfg.max_charges_to_reward_pct:
                    reasons.append(
                        f"Estimated round-trip charges INR {est_charges:.0f} "
                        f"({charge_pct:.3f}% of expected reward INR {total_expected_reward:.0f}) "
                        f"exceed max {self.risk_cfg.max_charges_to_reward_pct:.3f}%"
                    )

        if reasons:
            return RiskVerdict(
                approved=False,
                reasons=reasons,
                warnings=warnings,
                computed_rr=computed_rr,
                size_multiplier_applied=size_mult,
            )

        return RiskVerdict(
            approved=True,
            reasons=[],
            warnings=warnings,
            approved_lots=approved_lots,
            max_loss_cap_inr=max_loss_cap,
            estimated_margin_inr=est_margin,
            computed_rr=computed_rr,
            size_multiplier_applied=size_mult,
        )

    def record_trade_closed(
        self,
        state: DailyRiskState,
        symbol: str,
        pnl_inr: float,
        hit_stop_loss: bool,
        closed_at: datetime,
        total_effective_capital_inr: float | None = None,
    ) -> DailyRiskState:
        """Update realized PnL, symbol cooldown/attempts, and consecutive-loss pauses."""
        updated = state.model_copy(deep=True)
        updated.realized_pnl_inr = round(updated.realized_pnl_inr + pnl_inr, 2)
        updated.symbol_attempts[symbol] = updated.symbol_attempts.get(symbol, 0) + 1

        if hit_stop_loss and self.risk_cfg.symbol_cooldown_minutes > 0:
            updated.symbol_cooldown_until[symbol] = closed_at + timedelta(
                minutes=self.risk_cfg.symbol_cooldown_minutes
            )

        if pnl_inr < 0:
            updated.consecutive_losses += 1
            if (
                updated.consecutive_losses >= self.risk_cfg.consecutive_loss_trigger
                and self.risk_cfg.consecutive_loss_pause_minutes > 0
            ):
                updated.global_pause_until = closed_at + timedelta(
                    minutes=self.risk_cfg.consecutive_loss_pause_minutes
                )
        elif pnl_inr > 0:
            updated.consecutive_losses = 0
            updated.global_pause_until = None

        if total_effective_capital_inr is not None and total_effective_capital_inr > 0:
            max_dd = total_effective_capital_inr * (
                self.risk_cfg.max_daily_drawdown_pct / 100.0
            )
            if max(0.0, -updated.realized_pnl_inr) >= max_dd:
                updated.kill_switch_active = True
                updated.kill_switch_reason = (
                    f"Realized loss {updated.realized_pnl_inr:.2f} breached "
                    f"{self.risk_cfg.max_daily_drawdown_pct:.1f}% daily limit"
                )

        return updated
