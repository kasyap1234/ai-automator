"""Economic, expiry, and earnings event calendar loader."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import yaml

from ai_automator.models import EventItem


class EventCalendar:
    """Loads macro & symbol-specific scheduled events from YAML."""

    def __init__(self, events: list[EventItem] | None = None) -> None:
        self._events = sorted(events or [], key=lambda e: (e.date, e.time_ist))

    @classmethod
    def from_yaml(cls, path: Path | str) -> EventCalendar:
        cfg_path = Path(path)
        if not cfg_path.exists():
            return cls([])
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        items = [EventItem.model_validate(item) for item in raw.get("events", [])]
        return cls(items)

    def get_relevant_events(
        self,
        symbol: str,
        on_date: date,
        lookahead_days: int = 2,
    ) -> list[EventItem]:
        """Return macro and symbol-matching events within [on_date, on_date + lookahead_days]."""
        end_date = on_date + timedelta(days=lookahead_days)
        sym_upper = symbol.upper()
        return [
            ev
            for ev in self._events
            if on_date <= ev.date <= end_date and ev.scope.upper() in {"MACRO", sym_upper}
        ]
