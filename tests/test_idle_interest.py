from datetime import date

from ai_automator.backtest.engine import PlaybookResult


def _res(yield_pct: float) -> PlaybookResult:
    days = [date(2025, 1, 1), date(2025, 12, 31)]  # 365 calendar days
    return PlaybookResult(
        name="t",
        days=days,
        trades=[],
        initial_capital_inr=400_000.0,
        idle_yield_pct=yield_pct,
        cash_buffer_pct=0.10,
    )


def test_interest_on_parked_capital_over_calendar_span() -> None:
    r = _res(5.0)
    assert r.interest_inr() == 400_000 * 0.9 * 0.05  # 18,000
    s = r.summary()
    assert s["net_inr"] == 0  # trading P&L untouched
    assert s["interest_inr"] == 18_000
    assert s["roi_with_interest_pct"] == 4.5


def test_no_interest_fields_when_off_or_per_strategy() -> None:
    assert "interest_inr" not in _res(0.0).summary()
    assert "interest_inr" not in _res(5.0).summary(trades=[])
