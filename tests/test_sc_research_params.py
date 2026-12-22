"""SWING_CREDIT research switches (2026-12-05): conditional call side, DTE skip.
All default off; the defaults must leave SWING_CREDIT unchanged."""

from dataclasses import replace

from ai_automator.execution_models import PositionDirection
from ai_automator.strategies.playbook import (
    DayMemory,
    PlaybookParams,
    generate_intents,
)
from tests.test_rules_playbook import _ctx

SC_CTX = dict(minutes_since_open=360, dte=3, atm_iv=15.0, d_trend=1)


def test_default_swing_credit_is_a_bull_put_and_skips_downtrends() -> None:
    p = replace(PlaybookParams(), enabled=("SWING_CREDIT",))
    (intent, _), = generate_intents(_ctx(**SC_CTX), DayMemory(), p)
    assert intent.short_call is None and intent.short_put is not None
    assert intent.direction == PositionDirection.BULLISH
    assert generate_intents(_ctx(**{**SC_CTX, "d_trend": -1}), DayMemory(), p) == []


def test_conditional_call_side_rally_turns_the_put_spread_into_a_condor() -> None:
    p = replace(PlaybookParams(), enabled=("SWING_CREDIT",), sc_call_when="rally")
    ctx = _ctx(**SC_CTX, d_atr=100.0, d_low5=24_200.0 - 350.0)
    (intent, _), = generate_intents(ctx, DayMemory(), p)
    assert intent.structure == "iron_condor" and intent.direction == PositionDirection.NEUTRAL
    assert intent.short_call is not None and intent.short_put is not None
    quiet = _ctx(**SC_CTX, d_atr=100.0, d_low5=24_200.0 - 150.0)
    (intent, _), = generate_intents(quiet, DayMemory(), p)
    assert intent.short_call is None


def test_conditional_call_side_below_dma_sells_a_bear_call_in_a_downtrend() -> None:
    p = replace(PlaybookParams(), enabled=("SWING_CREDIT",), sc_call_when="below_dma")
    ctx = _ctx(**{**SC_CTX, "d_trend": -1}, sma50=25_000.0)
    (intent, _), = generate_intents(ctx, DayMemory(), p)
    assert intent.direction == PositionDirection.BEARISH and intent.short_put is None
    above = _ctx(**{**SC_CTX, "d_trend": -1}, sma50=24_000.0)
    assert generate_intents(above, DayMemory(), p) == []


def test_skip_dtes() -> None:
    p = replace(PlaybookParams(), enabled=("SWING_CREDIT",), sc_skip_dtes=(3,))
    assert generate_intents(_ctx(**SC_CTX), DayMemory(), p) == []
    assert len(generate_intents(_ctx(**{**SC_CTX, "dte": 2}), DayMemory(), p)) == 1
