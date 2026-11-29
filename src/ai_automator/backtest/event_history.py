"""Historical high-impact Indian macro events, for backtesting the event filters.

Sources: RBI monetary-policy pages and MPC schedule press releases (rbi.org.in), and Union
Budget presentation days. Times are the usual announcement times in IST. The live bot reads
upcoming events from ``config/events.yaml`` instead.
"""

from __future__ import annotations

from datetime import datetime

from ai_automator.strategies.playbook import EventWindow

_RBI_POLICY = [  # MPC resolution day, 10:00 IST
    "2024-08-08",
    "2024-10-09",
    "2024-12-06",
    "2025-02-07",
    "2025-04-09",
    "2025-06-06",
    "2025-08-06",  # scheduled Aug 5-7; decision announced Aug 6
    "2025-10-01",
    "2025-12-05",
    "2026-02-06",
    "2026-04-08",
    "2026-06-05",
    "2026-08-05",
    "2026-10-07",
]
_UNION_BUDGET = ["2024-07-23", "2025-02-01", "2026-02-01"]  # 11:00 IST


def historical_events() -> list[EventWindow]:
    out = [
        EventWindow(
            when=datetime.fromisoformat(f"{d}T10:00:00+05:30"), scope="MACRO", severity="HIGH"
        )
        for d in _RBI_POLICY
    ]
    out += [
        EventWindow(
            when=datetime.fromisoformat(f"{d}T11:00:00+05:30"), scope="MACRO", severity="HIGH"
        )
        for d in _UNION_BUDGET
    ]
    return sorted(out, key=lambda e: e.when)
