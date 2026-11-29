"""Expiry selection with 0DTE auto-roll and monthly stock roll rules."""

from __future__ import annotations

from datetime import date

from ai_automator.config import ExpiryConfig
from ai_automator.models import UnderlyingUniverseItem


def select_valid_expiry(
    item: UnderlyingUniverseItem,
    available_expiries: list[date],
    today: date,
    config: ExpiryConfig,
) -> tuple[date, int] | None:
    """Pick the nearest valid expiry respecting 0DTE auto-roll and stock early-roll rules."""
    future_expiries = sorted(exp for exp in set(available_expiries) if exp >= today)
    if not future_expiries:
        return None

    min_dte = 1 if (item.is_index and config.auto_roll_0dte) else (
        0 if item.is_index else config.stock_monthly_roll_dte + 1
    )

    for exp in future_expiries:
        dte = (exp - today).days
        if dte >= min_dte:
            return exp, dte
    return None
