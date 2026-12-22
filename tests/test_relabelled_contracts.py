"""NSE can move the expiry date of listed contracts; the backtest must still find their quotes."""

from datetime import date
from types import SimpleNamespace

import pandas as pd

from ai_automator.backtest import engine as eng
from ai_automator.backtest.daily_market import contract_symbol


def test_a_relabelled_contract_is_found_under_its_new_expiry():
    # NSE moved BANKNIFTY 2025-09-25 contracts to 2025-09-30 on 2025-08-01
    snap = pd.Timestamp("2025-08-01 15:15", tz="Asia/Kolkata")
    old = contract_symbol("BANKNIFTY", date(2025, 9, 25), 56500.0, "PE")
    new = contract_symbol("BANKNIFTY", date(2025, 9, 30), 56500.0, "PE")
    mkt = SimpleNamespace(quote={(new, snap.value): (990.0, 1000.0, 995.0)})
    o = SimpleNamespace(last_q={}, pos=SimpleNamespace(legs=[], underlying="BANKNIFTY"))
    assert eng._leg_quote(mkt, o, old, snap) == (990.0, 1000.0, 995.0)
    # a weekly 7 days away is a different contract, not a relabel
    week = contract_symbol("BANKNIFTY", date(2025, 10, 2), 56500.0, "PE")
    mkt = SimpleNamespace(quote={(week, snap.value): (1.0, 2.0, 1.5)})
    assert eng._relabelled_quote(mkt, old, snap) is None
